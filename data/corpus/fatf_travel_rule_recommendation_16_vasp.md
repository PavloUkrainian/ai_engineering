---
title: "FATF Recommendation 16 & EU TFR 2023/1113: Crypto Travel Rule and Unhosted Wallet Verification"
doc_type: standard
version_date: 2024-07-01
classification: public_normative_reference
---

# FATF Recommendation 16 & EU TFR 2023/1113: Crypto Travel Rule and Unhosted Wallet Verification

## 1. Mandatory Originator and Beneficiary Payload Fields

Under updated FATF Recommendation 16 (Wire Transfers & Virtual Asset Transfers) and EU Transfer of Funds Regulation (TFR, Regulation (EU) 2023/1113), Virtual Asset Service Providers (VASPs / CASPs) must transmit and verify complete originator and beneficiary identity metadata immediately and securely alongside—or prior to—any on-chain virtual asset transfer.

While FATF Recommendation 16 permits a de minimis threshold up to USD/EUR 1,000 for traditional cross-border wire transfers, EU TFR eliminates the de minimis exemption entirely for CASP-to-CASP crypto transfers: Travel Rule payload exchange applies starting from EUR 0.01.

Mandatory originator data elements include: 1) originator's full legal name; 2) originator's distributed ledger account address or unique transaction reference; 3) originator's residential address (including country and street), or official passport/national identity document number, or customer identification number, or date and place of birth. Mandatory beneficiary data elements include the beneficiary's full legal name and DLT wallet/account identifier.

## 2. Sunrise Issue, Counterparty VASP Due Diligence and IVMS101

Travel Rule payloads are serialized using the InterVASP Messaging Standard (IVMS101) and exchanged over end-to-end encrypted off-chain channels (TRISA, TRP, Notabene) before broadcasting the blockchain transaction. Before transmitting PII to a counterparty VASP, the ordering institution must perform Counterparty VASP Due Diligence: verifying active regulatory licensing, absence from OFAC/EU sanctions, and GDPR/data-protection adequacy.

If a beneficiary VASP receives a virtual asset transfer with missing, incomplete, or manifestly meaningless originator attributes (e.g., `name = 'Satoshi'` or masked placeholders), the receiving VASP must suspend crediting the funds, issue an automated RFI (Request for Information) within 3 business days, and reject or return the asset if valid IVMS101 data is not supplied.

## 3. Self-Hosted (Unhosted) Wallet Ownership Verification above EUR 1,000

For transfers involving a self-hosted (unhosted / non-custodial) blockchain address not controlled by a licensed VASP, CASPs must collect originator/beneficiary names and run blockchain analytics (Chainalysis / Elliptic KYT) for exposure to sanctioned mixers, darknet markets, or ransomware clusters on every transaction.

Whenever a transfer to or from a self-hosted wallet exceeds EUR 1,000 (single transfer or linked transfers), EU TFR Article 14(5) mandates technical verification that the customer actually owns or controls the private key of the external address — accomplished via Satoshi micro-deposit test, cryptographic message signing (EIP-712 / BIP-322) verified during the authenticated KYC session, or live wallet proof.
