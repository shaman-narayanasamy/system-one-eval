"""Confirm the API key works without spending anything or printing the key.

GET /v1/models is free. Reads TYPESAFE_API_KEY from the environment or from .env.
"""
import os
import sys

if not os.environ.get("TYPESAFE_API_KEY") and os.path.exists(".env"):
    for line in open(".env"):
        k, _, v = line.strip().partition("=")
        if k == "TYPESAFE_API_KEY" and v:
            os.environ[k] = v.strip().strip('"').strip("'")

key = os.environ.get("TYPESAFE_API_KEY", "")
if not key:
    sys.exit("No TYPESAFE_API_KEY found in the environment or in .env")
print(f"key found ({len(key)} characters, not shown)")

from typesafe_sdk import TypeSafeClient

with TypeSafeClient() as client:
    for m in client.models.list().models:
        print(f"  {m.name:14s} {m.release_date}  {m.description[:70]}")
print("key works")
