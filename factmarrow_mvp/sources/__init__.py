"""Authoritative-source clients: free, public, no-key government APIs.

  * PubMed E-utilities   (eutils.ncbi.nlm.nih.gov)
  * openFDA              (api.fda.gov)
  * ClinicalTrials.gov   (clinicaltrials.gov/api/v2)

Fetching this PUBLIC data is the application's purpose and is explicitly in scope.
Only the MODELS and infra stay local; the evidence comes from these public sources.
All requests go through ``http_cache`` so runs are checkpointed, reproducible and
replayable offline from captured fixtures.
"""
