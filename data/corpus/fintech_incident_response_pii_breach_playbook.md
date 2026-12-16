---
title: "FinTech Security Playbook: PII Breach Notification, Token Revocation and Regulatory SLA (NBU & GDPR)"
doc_type: policy
version_date: 2024-09-12
classification: public_normative_reference
---

# FinTech Security Playbook: PII Breach Notification, Token Revocation and Regulatory SLA (NBU & GDPR)

## 1. Incident Severity Matrix and Detection Triggers

This operational playbook governs cyber-incident response whenever customer identification artifacts — including passport scans, RNOCPP tax numbers, biometric selfie templates, or BankID OAuth payloads — are exposed to unauthorized access, exfiltration, or unmasked logging.

| Severity Tier | Scope of Exposure | Containment SLA | Executive Escalation |
| :--- | :--- | :--- | :--- |
| SEV-1 (Critical) | >= 100 KYC records or any unencrypted biometric/CSCA key | <= 15 minutes | CISO + CEO + DPO + MLRO |
| SEV-2 (High) | 10–99 records or single privileged API key compromise | <= 30 minutes | CISO + DPO + Platform Lead |
| SEV-3 (Medium) | 1–9 masked/partial records in internal staging logs | <= 4 hours | Security Operations + DPO |

Automated SIEM detectors trigger a SEV-2 alert immediately if any production service writes a raw 10-digit Modulo-11 valid RNOCPP or `+380` phone string into `logs/traces.jsonl` or external telemetry sinks.

## 2. Statutory Notification Deadlines: NBU 24h vs GDPR 72h

Regulated Ukrainian payment institutions and partner banks operate under overlapping statutory reporting regimes that require parallel legal notification tracks:

- **National Bank of Ukraine (NBU Resolution No. 95 Cyber Protection Rules):** Critical information security incidents (SEV-1 and qualifying SEV-2 events affecting payment availability or banking secrecy) must be preliminarily reported to the NBU Cyber Center (CSIRT-NBU) within **24 hours** of confirmed detection, followed by a root-cause forensic report within 10 business days.
- **GDPR Article 33 & Ukrainian Personal Data Protection Commissioner:** Breaches posing a risk to the rights and freedoms of natural persons must be notified to the supervisory authority within **72 hours** after becoming aware of the breach. Where high risk of identity theft exists (e.g., leaked passport series/number + RNOCPP), affected individuals must also be notified directly without undue delay under GDPR Article 34.

## 3. Cryptographic Containment, Key Rotation and Forensic Preservation

Within the initial 15-minute containment window, the on-call SRE must execute deterministic credential revocation without destroying volatile forensic evidence:

```bash
# 1. Snapshot compromised container memory & Redis audit keys to immutable WORM bucket
kyc-sec-cli forensics snapshot --env prod --target api-gateway --worm-retention 1825d
# 2. Immediately rotate API gateway HMAC secrets, BankID mTLS certs, and Redis ACL tokens
kyc-sec-cli keys rotate --scope all-kyc-tokens --grace-period 0s
```

All affected KYC object-storage pre-signed URLs must be invalidated globally, and every session token issued during the exposure window must be purged from Redis (`DEL kyc_session:*`) forcing full re-authentication.
