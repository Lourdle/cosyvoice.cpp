add_executable(test-llm-graph-reuse llm-graph-reuse.cpp)
target_link_libraries(test-llm-graph-reuse PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-llm-graph-reuse PRIVATE ../include)

add_executable(test-llm-weight-fusion llm-weight-fusion.cpp)
target_link_libraries(test-llm-weight-fusion PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-llm-weight-fusion PRIVATE ../include)

add_executable(test-dit-weight-fusion dit-weight-fusion.cpp)
target_link_libraries(test-dit-weight-fusion PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-dit-weight-fusion PRIVATE ../include)

add_executable(test-tts-stream tts-stream.cpp)
target_link_libraries(test-tts-stream PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-tts-stream PRIVATE ../include)

add_executable(test-kv-offload kv-cache-offload.cpp)
target_link_libraries(test-kv-offload PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-kv-offload PRIVATE ../include)

add_executable(test-llm-prefill-stop llm-prefill-stop.cpp)
target_link_libraries(test-llm-prefill-stop PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-llm-prefill-stop PRIVATE ../include)

add_executable(test-mmap-zerocopy mmap-zerocopy.cpp)
target_link_libraries(test-mmap-zerocopy PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-mmap-zerocopy PRIVATE ../include)

add_executable(test-mmap-delete mmap-delete.cpp)
target_link_libraries(test-mmap-delete PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-mmap-delete PRIVATE ../include)

add_executable(test-memory-zerocopy memory-zerocopy.cpp)
target_link_libraries(test-memory-zerocopy PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-memory-zerocopy PRIVATE ../include)

add_executable(test-gguf-parser gguf-parser.cpp)
target_link_libraries(test-gguf-parser PRIVATE common tools_common ggml)

add_executable(test-force-f32-mask force-f32-mask.cpp)
target_link_libraries(test-force-f32-mask PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-force-f32-mask PRIVATE ../include)

add_executable(test-force-f32-runtime force-f32-runtime.cpp)
target_link_libraries(test-force-f32-runtime PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-force-f32-runtime PRIVATE ../include)

add_executable(test-memory-pool memory-pool.cpp)
target_link_libraries(test-memory-pool PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-memory-pool PRIVATE ../include)

add_executable(test-sched-reserve sched-reserve.cpp)
target_link_libraries(test-sched-reserve PRIVATE cosyvoice common tools_common ggml)
target_include_directories(test-sched-reserve PRIVATE ../include)
