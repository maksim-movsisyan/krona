add_executable(krona_test_face_quadrature test_face_quadrature.cpp)
target_link_libraries(krona_test_face_quadrature PRIVATE krona_test_support krona::face_quadrature)

foreach(case IN ITEMS triangle quad warped prepared)
    add_test(NAME "numerics.face_quadrature.${case}"
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 1 ${MPIEXEC_PREFLAGS}
            "$<TARGET_FILE:krona_test_face_quadrature>" ${MPIEXEC_POSTFLAGS} "${case}")
    set_tests_properties("numerics.face_quadrature.${case}" PROPERTIES
        TIMEOUT 120 RUN_SERIAL TRUE LABELS "numerics;face_quadrature"
        ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
