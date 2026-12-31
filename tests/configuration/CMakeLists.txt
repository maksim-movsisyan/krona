# Keep local input validation independent of MPI initialization and device libraries.
add_executable(krona_test_configuration test_document.cpp)
target_link_libraries(krona_test_configuration PRIVATE krona::configuration krona::warnings)
target_include_directories(krona_test_configuration PRIVATE "${PROJECT_SOURCE_DIR}/tests")
foreach(case IN ITEMS composition presence types conversions alternatives diagnostics arrays syntax)
    krona_add_test(NAME "configuration.${case}" TARGET krona_test_configuration
        CASE "${case}" LABELS "configuration" NO_MPI)
endforeach()

add_executable(krona_test_configuration_mpi test_file.cpp)
target_link_libraries(krona_test_configuration_mpi PRIVATE
    krona_test_harness_host krona::configuration_mpi krona::boundary_scalar)
configure_file(patches.toml patches.toml COPYONLY)
foreach(ranks IN ITEMS 1 2 4)
    krona_add_test(NAME "configuration.file.mpi${ranks}" TARGET krona_test_configuration_mpi
        CASE shared RANKS "${ranks}" LABELS "configuration;mpi" SERIAL)
endforeach()

krona_add_expect_failure_test(NAME configuration.file.reject_value TARGET krona_test_configuration_mpi
    CASE reject_value RANKS 2 EXPECT "boundary_condition\[1\].scalar.invalid.value"
    REQUIRE_FATAL_PREFIX "[KRONA fatal]" LABELS "configuration;mpi;validation" SERIAL)

add_executable(krona_test_configuration_components test_components.cpp)
target_link_libraries(krona_test_configuration_components PRIVATE krona::configuration_components krona::warnings)
target_include_directories(krona_test_configuration_components PRIVATE "${PROJECT_SOURCE_DIR}/tests")
foreach(case IN ITEMS gradient reconstruction limiters quadrature time iteration tolerances linear trilinos output composition)
    krona_add_test(NAME "configuration.components.${case}" TARGET krona_test_configuration_components
        CASE "${case}" LABELS "configuration;components" NO_MPI)
endforeach()
