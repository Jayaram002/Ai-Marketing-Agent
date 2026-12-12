# Evaluation Report

- **Evaluated At (UTC):** 2026-12-12T15:38:54.570732+00:00
- **Output CSV:** `sample_run_output.csv`
- **Schema Header Exact Match:** True
- **Total Cases Evaluated:** 11
- **PASS:** 11 | **WARN:** 0 | **FAIL:** 0
- **Evidence Pass:** 11/11
- **Reasoning Pass:** 11/11
- **Decision Pass:** 11/11

## Per-Case Verdicts

| case_id | campaign_id | verdict | evidence | reasoning | decision | allocated / budget | reason & steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| case_01 | campaign_03 | PASS | PASS | PASS | PASS | $165.0 / $180.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_brief_and_scopes -> turn 1: tool_get_performance_report -> turn 1: tool_get_ab_tests_and_video_segments -> turn 1: tool_get_creatives -> turn 2: tool_inspect_creative_media) |
| case_02 | campaign_01 | PASS | PASS | PASS | PASS | $154.0 / $171.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_03 | campaign_02 | PASS | PASS | PASS | PASS | $73.0 / $185.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_04 | campaign_03 | PASS | PASS | PASS | PASS | $81.0 / $165.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_05 | campaign_04 | PASS | PASS | PASS | PASS | $127.0 / $182.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_06 | campaign_05 | PASS | PASS | PASS | PASS | $160.0 / $160.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_07 | campaign_06 | PASS | PASS | PASS | PASS | $143.0 / $200.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_08 | campaign_07 | PASS | PASS | PASS | PASS | $51.0 / $131.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_09 | campaign_08 | PASS | PASS | PASS | PASS | $164.0 / $200.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle -> turn 2: tool_get_creatives -> turn 3: tool_inspect_creative_media -> turn 4: tool_inspect_creative_media -> turn 5: tool_inspect_creative_media) |
| case_10 | campaign_09 | PASS | PASS | PASS | PASS | $128.0 / $177.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
| case_32 | campaign_22 | PASS | PASS | PASS | PASS | $40.0 / $40.0 | All evidence, reasoning, and constraint checks passed. (Steps: turn 1: tool_get_case_evidence_bundle) |
