---
doc_id: DOC-PUB-04
title: Creating an AIMS Account, Email Confirmation, and Signing In
stage: stage1_public
public_routes: ["/register", "/login", "/forgot-password"]
source_views: ["frontend/src/views/Register.vue", "frontend/src/views/Login.vue", "frontend/src/views/Terms.vue"]
last_verified: "2026-11-10"
---

## #register
Anyone studying or managing watersheds can register for a free AIMS account at **`/register`** (click **Get Started** or **Create Free Account** on the home page):
1. Complete the required fields: **Username**, **First Name**, **Last Name**, **Email**, **Password** (at least 8 characters meeting the form's password rules, typed twice to confirm), and **Affiliation**.
2. Optionally provide **Affiliation Details**, **Country**, and your **Purpose** for using AIMS.
3. Review and check **I accept the Terms and Conditions** (`/terms`) and complete the **reCAPTCHA** verification, then click **Register**.

## #confirm-and-login
- **Email Confirmation Required Before First Login:** After registering, check your email inbox (and spam/junk folder) for an **email confirmation link** (`/confirm-email/...`). Attempting to log in before confirming your email returns a reminder to verify your email address first.
- **Signing In (`/login`):** Once your email is confirmed, go to **`/login`**, enter your **Username or Email** and **Password**, and click **Login** to open your **Dashboard** (`/dashboard`).
- **Password Recovery (`/forgot-password`):** If you forget your password, click **Forgot password?** on `/login` (or visit **`/forgot-password`**) to request a password-reset email link.
- **Support:** If confirmation emails are blocked by institutional mail filters or you encounter account issues, email **`aims-system@ncche.olemiss.edu`**.

