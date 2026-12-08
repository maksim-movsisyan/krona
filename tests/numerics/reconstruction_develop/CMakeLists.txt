add_executable(krona_test_reconstruction_develop test_core.cpp)
target_link_libraries(krona_test_reconstruction_develop PRIVATE krona_test_support krona::reconstruction_develop)

add_executable(krona_test_reconstruction_develop_mesh test_mesh.cpp)
target_link_libraries(krona_test_reconstruction_develop_mesh
    PRIVATE krona_test_support krona::reconstruction_develop_mesh krona::halo)

function(krona_reconstruction_develop_test case target ranks)
    set(name "numerics.reconstruction_develop.${case}")
    add_test(NAME "${name}"
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${ranks}" ${MPIEXEC_PREFLAGS}
            "$<TARGET_FILE:${target}>" ${MPIEXEC_POSTFLAGS} "${case}")
    set_tests_properties("${name}" PROPERTIES
        TIMEOUT 120 RUN_SERIAL TRUE PROCESSORS "${ranks}"
        LABELS "numerics;reconstruction_develop"
        ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endfunction()

foreach(case IN ITEMS prepared_stencils coupled_limiter schemes)
    krona_reconstruction_develop_test("${case}" krona_test_reconstruction_develop 1)
endforeach()
krona_reconstruction_develop_test(mesh krona_test_reconstruction_develop_mesh 1)
krona_reconstruction_develop_test(distributed krona_test_reconstruction_develop_mesh 2)

# The explicit stencil deliberately uses a non-contiguous value layout.
add_test(NAME numerics.reconstruction_develop.reject_short_stencil
    COMMAND "${CMAKE_COMMAND}"
        "-DPROGRAM=$<TARGET_FILE:krona_test_reconstruction_develop>"
        "-DCASE=reject_short_stencil" "-DEXPECT=Reconstruction develop: value extent is too short"
        "-DMPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE}" "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
        "-DMPIEXEC_PREFLAGS=${MPIEXEC_PREFLAGS}" "-DMPIEXEC_POSTFLAGS=${MPIEXEC_POSTFLAGS}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/../reconstruction/expect_failure.cmake")
set_tests_properties(numerics.reconstruction_develop.reject_short_stencil PROPERTIES
    TIMEOUT 60 RUN_SERIAL TRUE LABELS "numerics;reconstruction_develop"
    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

add_subdirectory(quadratic)
