# Options must remain usable in a host-only target without a parser or a linear algebra backend.
add_executable(krona_test_solver_options test_options.cpp)
target_link_libraries(krona_test_solver_options PRIVATE krona_test_harness_host krona::solver_options)
krona_add_test(NAME solvers.options.defaults TARGET krona_test_solver_options CASE defaults
    LABELS "solvers;options" SERIAL)

add_executable(krona_test_solver_config test_config.cpp)
target_link_libraries(krona_test_solver_config PRIVATE krona_test_harness_host
    krona::transport_scalar_config krona::transport_compressible_config krona::transport_incompressible_config)
foreach(case IN ITEMS defaults overrides coupled)
    krona_add_test(NAME "solvers.options.config.${case}" TARGET krona_test_solver_config
        CASE "${case}" LABELS "solvers;options;config" SERIAL)
endforeach()

set(invalid_options zero_tolerances unsupported_limiter unknown_scheme flow_tags thermal_tags)
set(messages "at least one nonzero value" "cell_limiter" "scheme" "unexpected key 'mpi'" "unexpected key 'gradient_tag'")
foreach(case message IN ZIP_LISTS invalid_options messages)
    krona_add_expect_failure_test(NAME "solvers.options.config.${case}" TARGET krona_test_solver_config
        CASE "${case}" EXPECT "${message}" REQUIRE_FATAL_PREFIX "[KRONA fatal]"
        LABELS "solvers;options;config;validation" SERIAL)
endforeach()

# Table overloads must report errors locally without an initialized MPI runtime.
add_executable(krona_test_transport_sections test_sections.cpp)
target_link_libraries(krona_test_transport_sections PRIVATE krona::warnings krona::configuration
    krona::transport_scalar_config krona::transport_compressible_config krona::transport_incompressible_config)
target_include_directories(krona_test_transport_sections PRIVATE "${PROJECT_SOURCE_DIR}/tests")
foreach(case IN ITEMS shared scalar gas flow equations precision)
    krona_add_test(NAME "solvers.options.sections.${case}" TARGET krona_test_transport_sections
        CASE "${case}" LABELS "solvers;options;config" NO_MPI)
endforeach()
