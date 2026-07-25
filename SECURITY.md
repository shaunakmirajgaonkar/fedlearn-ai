# Security policy

## Supported versions

This project is under active development on `main`. Security fixes are
applied to the latest commit only; there are no separately maintained release
branches at this time.

## Reporting a vulnerability

If you find a security or privacy issue (for example: a way for secure
aggregation masks to fail to cancel, a differential privacy budget that
under-reports actual spend, or a way for the coordinator to recover an
individual client's raw update), please report it privately rather than
opening a public issue:

- Open a private security advisory on GitHub
  (Repo → Security → "Report a vulnerability"), or
- Contact the maintainer directly via the email listed on the GitHub profile.

Please include:
- A description of the issue and its impact
- Steps to reproduce (session configuration, number of rounds, etc.)
- Why it violates the privacy guarantee the affected mechanism is supposed
  to provide

We'll acknowledge reports as soon as possible and aim to follow up with a fix
or mitigation plan.

## Scope notes and limitations — please read before relying on this for real data

**This project implements real federated learning algorithms (FedAvg,
differential privacy, additive secure aggregation) correctly, but it is not
a production deployment and should not be used with real sensitive data
(real patient records, real financial data, etc.) without substantial
additional work.**

Specifically, this project does NOT provide:
- Network transport security (TLS/mTLS between real, separate machines)
- A production key-exchange or credential-management protocol
- Certified regulatory compliance (HIPAA, GDPR, SOC 2, or similar)
- Protection against a malicious or compromised client injecting a
  poisoned update
- Formal privacy accounting beyond a straightforward linear epsilon
  composition (a conservative approximation, not the tightest possible
  bound)

If you intend to use these algorithms across real organizational or device
boundaries with real sensitive data, treat this repository as a reference
implementation of the core algorithms, and engage a security/compliance
review before any real deployment.
