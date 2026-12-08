add_executable(krona_test_reconstruction_quadratic test_quadratic.cpp)
target_link_libraries(krona_test_reconstruction_quadratic
    PRIVATE krona_test_support krona::reconstruction_develop_mesh krona::mesh_host)
foreach(case IN ITEMS moments exactness convergence fallback imported_samples)
    krona_reconstruction_develop_test("quadratic_${case}" krona_test_reconstruction_quadratic 1)
endforeach()
