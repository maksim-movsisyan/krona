add_executable(krona_test_snapshot_writer test_writer.cpp)
target_link_libraries(krona_test_snapshot_writer PRIVATE krona_test_harness krona::snapshot)

krona_add_test(
    NAME snapshot.writer.chunks
    TARGET krona_test_snapshot_writer
    CASE chunks
    LABELS "snapshot;unit")

foreach(ranks IN ITEMS 1 4)
    krona_add_test(
        NAME "snapshot.writer.roundtrip.np${ranks}"
        TARGET krona_test_snapshot_writer
        CASE roundtrip
        RANKS "${ranks}"
        LABELS "snapshot;mpi"
        TIMEOUT 90)
endforeach()

function(snapshot_reject case diagnostic ranks)
    krona_add_expect_failure_test(
        NAME "snapshot.writer.reject_${case}"
        TARGET krona_test_snapshot_writer
        CASE "${case}"
        EXPECT "${diagnostic}"
        RANKS "${ranks}"
        LABELS "snapshot;contract"
        TIMEOUT 30)
endfunction()

snapshot_reject(early_write "finalize before writing" 1)
snapshot_reject(late_add "registration is closed" 1)
snapshot_reject(twice "already finalized" 1)
snapshot_reject(empty "no fields registered" 1)
snapshot_reject(duplicate "duplicate field name" 1)
snapshot_reject(length "source length does not match" 1)
snapshot_reject(unsupported "unsupported automatic field location" 1)
snapshot_reject(schema "metadata differs across ranks" 2)

add_executable(krona_test_snapshot_computed test_computed.cpp)
target_link_libraries(krona_test_snapshot_computed PRIVATE krona_test_harness krona::snapshot)

foreach(ranks IN ITEMS 1 4)
    krona_add_test(
        NAME "snapshot.computed.roundtrip.np${ranks}"
        TARGET krona_test_snapshot_computed
        CASE roundtrip
        RANKS "${ranks}"
        LABELS "snapshot;mpi"
        TIMEOUT 90)
endforeach()

krona_add_test(
    NAME snapshot.computed.chunks
    TARGET krona_test_snapshot_computed
    CASE chunks
    LABELS "snapshot;unit")

function(computed_reject case diagnostic ranks)
    krona_add_expect_failure_test(
        NAME "snapshot.computed.reject_${case}"
        TARGET krona_test_snapshot_computed
        CASE "${case}"
        EXPECT "${diagnostic}"
        RANKS "${ranks}"
        LABELS "snapshot;contract"
        TIMEOUT 30)
endfunction()

computed_reject(invalid "evaluator reported an invalid result for 'second'" 2)
computed_reject(missing "missing result for 'second'" 1)
computed_reject(duplicate "duplicate result for 'first'" 1)
computed_reject(overflow "nonfinite or out-of-range result for 'overflow'" 1)
computed_reject(nan "nonfinite or out-of-range result for 'nan'" 1)
computed_reject(integer "nonfinite or out-of-range result for 'integer'" 1)
computed_reject(collision "duplicate field name" 1)

add_executable(krona_test_snapshot_reader test_reader.cpp)
target_link_libraries(krona_test_snapshot_reader PRIVATE krona_test_harness krona::snapshot)

foreach(ranks IN ITEMS 1 4)
    krona_add_test(
        NAME "snapshot.reader.roundtrip.np${ranks}"
        TARGET krona_test_snapshot_reader
        CASE roundtrip
        RANKS "${ranks}"
        LABELS "snapshot;mpi"
        TIMEOUT 90)
endforeach()

foreach(case IN ITEMS fallback chunks)
    krona_add_test(
        NAME "snapshot.reader.${case}"
        TARGET krona_test_snapshot_reader
        CASE "${case}"
        LABELS "snapshot;unit")
endforeach()

function(reader_reject case diagnostic)
    krona_add_expect_failure_test(
        NAME "snapshot.reader.reject_${case}"
        TARGET krona_test_snapshot_reader
        CASE "${case}"
        EXPECT "${diagnostic}"
        REMOVE_FILES "reject_${case}.h5"
        LABELS "snapshot;contract"
        TIMEOUT 30)
endfunction()

reader_reject(empty "no input fields registered")
reader_reject(length "incorrect destination length")
reader_reject(late "reader registration is closed")
reader_reject(missing "field 'missing' is missing")
reader_reject(boundary "field 'p' is missing")
reader_reject(width "unexpected component count")
reader_reject(integer "must be integral")
reader_reject(floating "must be floating point")
reader_reject(negative "field 'ids' contains nonfinite or out-of-range values")
reader_reject(overflow "field 'p' contains nonfinite or out-of-range values")
reader_reject(nonfinite "field 'p' contains nonfinite or out-of-range values")
reader_reject(mesh "different mesh decomposition")
reader_reject(duplicate "duplicate field name")

add_executable(krona_test_snapshot_schedule test_schedule.cpp)
target_link_libraries(krona_test_snapshot_schedule PRIVATE krona_test_harness krona::snapshot)

foreach(ranks IN ITEMS 1 4)
    krona_add_test(
        NAME "snapshot.schedule.paths.np${ranks}"
        TARGET krona_test_snapshot_schedule
        CASE paths
        RANKS "${ranks}"
        LABELS "snapshot;mpi"
        TIMEOUT 30)
endforeach()

function(schedule_reject case diagnostic ranks)
    krona_add_expect_failure_test(
        NAME "snapshot.schedule.reject_${case}"
        TARGET krona_test_snapshot_schedule
        CASE "${case}"
        EXPECT "${diagnostic}"
        RANKS "${ranks}"
        LABELS "snapshot;contract"
        TIMEOUT 30)
endfunction()

schedule_reject(overflow "physical step index overflow" 1)
schedule_reject(filename "expected a final filename" 1)
schedule_reject(mismatch "schedule differs across ranks" 2)
