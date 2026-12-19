add_executable(krona_test_diagnostics test_status.cpp)
target_link_libraries(krona_test_diagnostics PRIVATE krona_test_support krona::diagnostics)

add_test(NAME diagnostics.status
    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1
            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:krona_test_diagnostics> ${MPIEXEC_POSTFLAGS})
set_tests_properties(diagnostics.status PROPERTIES LABELS "diagnostics;unit" TIMEOUT 60)
