# VisionGuard Edge — Plant Operator Standard Operating Procedure (SOP)

1. **Daily Startup:** Open the Liquid Glass HMI at `http://<edge-ip>:8000` and verify `LIVE` WebSocket badge and `SHADOW`/`ACTIVE` status.
2. **SKU Changeover (<2 min):** Place 24–30 golden normal parts on the line, click **Absorb 10 Normal Frames** (or **Calibrate New SKU**), and verify PASS rate stabilizes >98%.
3. **Approving Hydrogen Agent Proposals:** When a `DecisionCard` appears, review the `proposal_hash`, diff, and risk badge, then slide **Slide to Approve** (or tap **Deny**).
4. **Emergency Stop:** Tap **Kill Switch** in the bottom Floating Mini-Player (or run `LOCKDOWN` in VG-DSL Commander) to block all agent mutations in `<0.1 ms`.
5. **Audit Verification:** Open **Verification & Audit** and click **Verify Chain Now** to confirm zero log tampering.
