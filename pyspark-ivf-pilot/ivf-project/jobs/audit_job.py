"""Dataproc entry point for stage 01. Submit with scripts/gcp_submit.sh jobs/audit_job.py -- <args>."""
from ivf.audit import main

if __name__ == "__main__":
    main()
