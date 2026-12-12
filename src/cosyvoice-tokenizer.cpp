#include "cosyvoice-tokenizer.h"
#include "cosyvoice-loader.h"
#include "unicode.h"

#include <format>
#include <algorithm>
#include <forward_list>
#include <queue>
#include <unordered_map>

enum token_type {
    TOKEN_TYPE_NORMAL = 1,
    TOKEN_TYPE_CONTROL = 3,
    TOKEN_TYPE_UNUSED = 5
};

struct token_data {
    std::string_view text;
    token_type type;
};

struct llm_tokenizer {
    llm_tokenizer() = default;
    virtual ~llm_tokenizer() = default;
};

struct pair_hash {
    size_t operator()(const std::pair<std::string_view, std::string_view>& p) const {
        return std::hash<std::string_view>{}(p.first) ^
            (std::hash<std::string_view>{}(p.second) << 1);
    }
};

enum class fragment_buffer_kind {
    token,
    raw_text
};

struct fragment_buffer_variant {
    fragment_buffer_variant(int _token)
        :
        type(fragment_buffer_kind::token),
        token(_token),
        raw_text(),
        offset(0),
        length(0) {
    }

    fragment_buffer_variant(const std::string_view& _raw_text, int64_t _offset, int64_t _length)
        :
        type(fragment_buffer_kind::raw_text),
        token(-1),
        raw_text(_raw_text),
        offset(_offset),
        length(_length) {
        GGML_ASSERT(_offset >= 0);
        GGML_ASSERT(_length >= 1);
        GGML_ASSERT(offset + length <= raw_text.length());
    }

    const fragment_buffer_kind type;
    const int token;
    const std::string_view raw_text;
    const uint64_t offset;
    const uint64_t length;
};

struct llm_symbol {
    using index = int;
    index prev;
    index next;
    const char* text;
    size_t n;
};

static_assert(std::is_trivially_copyable<llm_symbol>::value, "llm_symbol is not trivially copyable");

template<typename T, typename Container = vector<T>, typename Compare = std::less<typename Container::value_type>>
class llm_priority_queue : public std::priority_queue<T, Container, Compare> {
public:
    using std::priority_queue<T, Container, Compare>::priority_queue;

    T pop_move() {
        T item = std::move(this->c.front());
        std::pop_heap(this->c.begin(), this->c.end(), this->comp);
        this->c.pop_back();
        return item;
    }

    void pop() = delete;

    void clear() {
        this->c.clear();
    }
};

struct llm_bigram_bpe {
    struct comparator {
        bool operator()(const llm_bigram_bpe& l, const llm_bigram_bpe& r) const {
            return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
        }
    };

    using queue_storage = vector<llm_bigram_bpe>;
    using queue = llm_priority_queue<llm_bigram_bpe, queue_storage, comparator>;
    llm_symbol::index left;
    llm_symbol::index right;
    size_t left_n;
    size_t right_n;
    int rank;
};

struct llm_tokenizer_bpe : llm_tokenizer {
    explicit llm_tokenizer_bpe(gguf_metadata_loader& loader)
        : splitter(loader.get_string("tokenizer.pre_tokenizer.regex")) {}

    unicode_regex_splitter splitter;
};

struct llm_tokenizer_bpe_scratch {
    vector<llm_symbol> symbols;
    vector<llm_symbol> symbols_final;
    llm_bigram_bpe::queue    work_queue;
};

struct llm_tokenizer_bpe_session {
    llm_tokenizer_bpe_session(const cosyvoice_vocab& vocab, const llm_tokenizer_bpe& tokenizer, llm_tokenizer_bpe_scratch& scratch)
        : vocab(vocab), tokenizer(tokenizer), scratch(scratch) {}

    void tokenize(const std::string_view& text, vector<int>& output) {
        output.reserve(output.size() + text.size());

        const auto word_collection = tokenizer.splitter.split(text);

        scratch.symbols_final.clear();

        for (const auto& word : word_collection) {
            scratch.work_queue.clear();
            scratch.symbols.clear();

            int index = 0;
            size_t offset = 0;

            while (offset < word.size()) {
                llm_symbol sym;
                size_t char_len = std::min(word.size() - offset, (size_t)unicode_len_utf8(word[offset]));
                sym.text = word.c_str() + offset;
                sym.n = char_len;
                offset += sym.n;
                sym.prev = index - 1;
                sym.next = offset == word.size() ? -1 : index + 1;
                index++;
                scratch.symbols.emplace_back(sym);
            }
            for (int i = 1; i < (int)scratch.symbols.size(); ++i) {
                add_new_bigram(i - 1, i);
            }

            // build token(s)
            while (!scratch.work_queue.empty()) {
                auto bigram = scratch.work_queue.pop_move();

                auto& left_symbol = scratch.symbols[bigram.left];
                auto& right_symbol = scratch.symbols[bigram.right];

                if (left_symbol.n == 0 || right_symbol.n == 0) {
                    continue;
                }
                if (left_symbol.n != bigram.left_n || right_symbol.n != bigram.right_n) {
                    continue;  // Skip this bigram if it's outdated
                }

                // merge the right sym into the left one
                left_symbol.n += right_symbol.n;
                right_symbol.n = 0;

                // remove the right sym from the chain
                left_symbol.next = right_symbol.next;
                if (right_symbol.next >= 0) {
                    scratch.symbols[right_symbol.next].prev = bigram.left;
                }

                add_new_bigram(left_symbol.prev, bigram.left);  // left side of current symbol
                add_new_bigram(bigram.left, left_symbol.next);  // right side of current symbol
            }

            // add the finished tokens to the final list in order
            for (const auto& sym : scratch.symbols) {
                if (sym.n > 0) {
                    scratch.symbols_final.emplace_back(sym);
                }
            }
        }

        for (const auto& symbol : scratch.symbols_final) {
            if (symbol.n == 0) {
                continue;
            }

            const std::string_view str(symbol.text, symbol.n);
            const auto token = vocab.text_to_token(str);

            if (token == -1) {
                for (size_t j = 0; j < str.size(); ++j) {
                    auto token_multibyte = vocab.text_to_token(str.substr(j, 1));
                    if (token_multibyte != -1) {
                        output.push_back(token_multibyte);
                    }
                }
            }
            else {
                output.push_back(token);
            }
        }
    }

private:
    void add_new_bigram(int left, int right) {
        if (left == -1 || right == -1) {
            return;
        }
        const auto& left_symbol = scratch.symbols[left];
        const auto& right_symbol = scratch.symbols[right];
        const int rank_found = vocab.find_bpe_rank(
            std::string_view(left_symbol.text, left_symbol.n),
            std::string_view(right_symbol.text, right_symbol.n));

        if (rank_found < 0) {
            return;
        }

        scratch.work_queue.push(llm_bigram_bpe{
            left, right, left_symbol.n, right_symbol.n, rank_found });
    }

    const cosyvoice_vocab&   vocab;
    const llm_tokenizer_bpe& tokenizer;
    llm_tokenizer_bpe_scratch& scratch;
};

struct cosyvoice_vocab::impl {
    void partition_special_tokens(forward_list<fragment_buffer_variant>& buffer, bool parse_special) const;

    std::unique_ptr<char[]> text_pool;
    uint32_t n_id_to_token = 0;
    uint32_t n_cache_special_tokens = 0;
    std::unordered_map<std::string_view, int> token_to_id;
    std::unique_ptr<token_data[]>          id_to_token;
    std::unique_ptr<int[]>                 cache_special_tokens;
    std::unordered_map<std::pair<std::string_view, std::string_view>, int, pair_hash> bpe_ranks;
    std::unique_ptr<llm_tokenizer>       tokenizer;
};

cosyvoice_vocab::cosyvoice_vocab() : pimpl_(new impl()) {}
cosyvoice_vocab::~cosyvoice_vocab() { if (get_ref_count() == 1) delete pimpl_; }

void cosyvoice_vocab::impl::partition_special_tokens(forward_list<fragment_buffer_variant>& buffer, bool parse_special) const {
    for (uint32_t i = 0; i != n_cache_special_tokens; ++i) {
        const int special_id = cache_special_tokens[i];
        const auto& data = id_to_token[special_id];
        const auto& text = data.text;

        if (!parse_special && data.type == TOKEN_TYPE_CONTROL) continue;

        // Split every raw-text fragment around matches for this special token.
        forward_list<fragment_buffer_variant>::iterator it = buffer.begin();
        while (it != buffer.end()) {
            auto& fragment = (*it);

            if (fragment.type == fragment_buffer_kind::raw_text) {
                const auto raw_text = fragment.raw_text;

                auto raw_text_base_offset = fragment.offset;
                auto raw_text_base_length = fragment.length;

                // Keep partitioning the current fragment until no more matches remain.
                while (true) {
                    // The search starts at the fragment offset, but the returned index is still
                    // relative to the original string view.
                    auto match = std::string_view(raw_text.data(), raw_text_base_offset + raw_text_base_length).find(text, raw_text_base_offset);

                    // No more matches in this fragment for the current special token.
                    if (match == std::string_view::npos) break;

                    auto source = std::distance(buffer.begin(), it);

                    // Emit the text to the left of the matched token first.
                    if (match > raw_text_base_offset) {
                        const int64_t left_remainder_offset = raw_text_base_offset;
                        int64_t left_remainder_length = match - raw_text_base_offset;

                        if (left_remainder_length > 0) {
                            buffer.emplace_after(it, raw_text, left_remainder_offset, left_remainder_length);
                            it++;
                        }
                    }

                    // Emit the matched special token.
                    buffer.emplace_after(it, special_id);
                    it++;

                    // Keep the remaining text on the right for the next iteration.
                    if (match + text.length() < raw_text_base_offset + raw_text_base_length) {
                        int64_t right_remainder_offset = match + text.length();
                        int64_t right_remainder_length = raw_text_base_length - ((match - raw_text_base_offset) + text.length());

                        if (right_remainder_length > 0) {
                            buffer.emplace_after(it, raw_text, right_remainder_offset, right_remainder_length);
                            it++;
                        }

                        if (source == 0) {
                            buffer.erase_after(buffer.before_begin());
                        }
                        else {
                            buffer.erase_after(std::next(buffer.begin(), (source - 1)));
                        }

                        raw_text_base_offset = right_remainder_offset;
                        raw_text_base_length = right_remainder_length;
                    }
                    else {
                        if (source == 0) {
                            buffer.erase_after(buffer.before_begin());
                        }
                        else {
                            buffer.erase_after(std::next(buffer.begin(), (source - 1)));
                        }
                        break;
                    }
                }
            }
            it++;
        }
    }
}

void cosyvoice_vocab::load(gguf_metadata_loader& loader) {
    GGML_ASSERT(loader.get_string("tokenizer.model.type") == "BPE");

    const auto token_idx = loader.parser.find_key("tokenizer.vocab.tokens");

    const auto toktype_idx = loader.parser.find_key("tokenizer.vocab.token_types");
    const auto toktypes = reinterpret_cast<const int*>(loader.parser.arr_data(toktype_idx));

    const auto merges_keyidx = loader.parser.find_key("tokenizer.model.merges");

    const auto n_tokens = static_cast<int>(loader.parser.arr_n(token_idx));
    const auto n_merges = static_cast<int>(loader.parser.arr_n(merges_keyidx));

    size_t pool_size = 0;
    for (int i = 0; i != n_tokens; i++) {
        const std::string_view word = loader.parser.arr_str(token_idx, i);
        pool_size += word.empty() ? std::formatted_size("[EMPTY_{}]", i) : word.size();
    }
    for (int i = 0; i < n_merges; i++)
        pool_size += loader.parser.arr_str(merges_keyidx, i).size();

    uint32_t n_special_tokens = 0;
    for (int i = 0; i != n_tokens; ++i) {
        if (toktypes[i] == TOKEN_TYPE_CONTROL)
            ++n_special_tokens;
    }

    pimpl_->n_id_to_token = static_cast<uint32_t>(n_tokens);
    pimpl_->id_to_token = std::make_unique<token_data[]>(n_tokens);
    pimpl_->n_cache_special_tokens = n_special_tokens;
    pimpl_->cache_special_tokens = std::make_unique<int[]>(n_special_tokens);
    pimpl_->text_pool = std::make_unique<char[]>(pool_size);
    char* pool = pimpl_->text_pool.get();
    size_t pool_offset = 0;
    uint32_t cache_special_offset = 0;

    for (int i = 0; i != n_tokens; i++) {
        const std::string_view word = loader.parser.arr_str(token_idx, i);

        size_t word_len;
        if (word.empty()) {
            word_len = std::formatted_size("[EMPTY_{}]", i);
            std::format_to(pool + pool_offset, "[EMPTY_{}]", i);
        }
        else {
            word_len = word.size();
            std::copy(word.begin(), word.end(), pool + pool_offset);
        }

        auto& token_data = pimpl_->id_to_token[i];
        token_data.text = std::string_view(pool + pool_offset, word_len);
        pool_offset += word_len;

        pimpl_->token_to_id[token_data.text] = i;

        token_data.type = static_cast<token_type>(toktypes[i]);

        if (token_data.type == TOKEN_TYPE_CONTROL)
            pimpl_->cache_special_tokens[cache_special_offset++] = i;
    }
    GGML_ASSERT(pimpl_->n_id_to_token == pimpl_->token_to_id.size());
    GGML_ASSERT(cache_special_offset == pimpl_->n_cache_special_tokens);

    for (int i = 0; i < n_merges; i++) {
        const std::string_view word = loader.parser.arr_str(merges_keyidx, i);
        std::copy(word.begin(), word.end(), pool + pool_offset);
        const std::string_view line(pool + pool_offset, word.size());
        pool_offset += word.size();

        std::string_view first;
        std::string_view second;

        const size_t pos = line.find(' ', 1);

        if (pos != std::string_view::npos) {
            first = line.substr(0, pos);
            second = line.substr(pos + 1);
        }

        pimpl_->bpe_ranks.emplace(std::make_pair(first, second), i);
    }

    pimpl_->tokenizer = std::make_unique<llm_tokenizer_bpe>(loader);

    std::sort(pimpl_->cache_special_tokens.get(), pimpl_->cache_special_tokens.get() + pimpl_->n_cache_special_tokens,
        [&](const int a, const int b) {
            return pimpl_->id_to_token[a].text.size() > pimpl_->id_to_token[b].text.size();
        }
    );
}

void cosyvoice_vocab::tokenize(
    const std::string_view& raw_text,
    vector<int>& output,
    bool parse_special) const {

    output.clear();
    forward_list<fragment_buffer_variant> fragment_buffer;

    if (!raw_text.empty()) {
        fragment_buffer.emplace_front(raw_text, 0, raw_text.length());
        pimpl_->partition_special_tokens(fragment_buffer, parse_special);
    }

    static thread_local llm_tokenizer_bpe_scratch scratch;
    llm_tokenizer_bpe_session session(*this, *static_cast<llm_tokenizer_bpe*>(pimpl_->tokenizer.get()), scratch);

    for (const auto& fragment : fragment_buffer) {
        if (fragment.type == fragment_buffer_kind::raw_text) {
            auto text = fragment.raw_text.substr(fragment.offset, fragment.length);

            session.tokenize(text, output);
        }
        else output.push_back(fragment.token);
    }
}

int cosyvoice_vocab::text_to_token(std::string_view text) const {
    auto it = pimpl_->token_to_id.find(text);
    if (it != pimpl_->token_to_id.end()) {
        return (*it).second;
    }
    return -1;
}

int cosyvoice_vocab::find_bpe_rank(std::string_view token_left, std::string_view token_right) const {
    GGML_ASSERT(token_left.find(' ') == std::string_view::npos);
    GGML_ASSERT(token_left.find('\n') == std::string_view::npos);
    GGML_ASSERT(token_right.find(' ') == std::string_view::npos);
    GGML_ASSERT(token_right.find('\n') == std::string_view::npos);

    auto it = pimpl_->bpe_ranks.find(std::make_pair(token_left, token_right));
    if (it == pimpl_->bpe_ranks.end()) {
        return -1;
    }

    return it->second;
}

uint32_t cosyvoice_tokenizer::tokenize(const char* text, uint32_t text_len, cosyvoice_tokenization_result_t result, bool parse_special)
{
    cosyvoice_vocab::tokenize(std::string_view(text, text_len), static_cast<cosyvoice_tokenization_result_impl*>(result)->tokens, parse_special);
    return static_cast<uint32_t>(static_cast<cosyvoice_tokenization_result_impl*>(result)->tokens.size());
}
