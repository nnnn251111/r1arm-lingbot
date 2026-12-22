# Publication checks

Prepared on 2026-12-21 (Asia/Shanghai).

Two standalone recipe/scheduler tests passed without importing model weights or launching GPU work. The current 50k recipe preserves original teachers and camera mapping. No training, checkpoint reload or depth inference was rerun in this publication.

The parent GIT/check_publication.py audits the Git index for large/model/data payloads, nested repositories, common credential signatures, syntax and authored relative links. Its scope does not certify absence of every possible secret or third-party license obligation. Source inventories are in SOURCE_MANIFEST.json.

The listed standalone tests also passed from a fresh export of the staged source, with the required installed dependencies supplied externally.
