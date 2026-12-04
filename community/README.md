# Community journal
The public journal shows opt-in, curated browser predictions ranked by total or recent +1s. Counts track interest, not accuracy. The lab keeps private, custom, incomplete and native runs out of shared storage. Public cards carry only a public compound identifier, a reference identifier, a concentration, precision, and model-predicted residual gene directions. Client submissions are not cryptographically attested. No prompts, profiles, names, account emails, experiment archives or raw logs are part of this feature. The initial share flow is for the hosted Q4 model and the public A549 Tahoe baseline. The native batch remains private.

The hosted Worker uses the deployment platform’s authenticated per-Site identity, one +1 per account per result, same-origin writes, and D1. Anonymous readers can browse after public access is enabled. The contributor can remove their card. Seven-day votes define Trending. New and all-time Top are separate views. The local preview uses a signed browser identity instead of the platform sign-in.

## Run the local preview
Use Node 22 or newer. Point COMMUNITY_DB outside the source tree, set COMMUNITY_GENES to the bundled public vocabulary and COMMUNITY_SECRET to a random local secret of at least 43 characters. Start `node community/server.mjs`, then open http://127.0.0.1:4178/. Existing GitHub Pages remains a static local-inference lab; production community storage uses a server-backed host.

`node --test community/*.test.mjs` exercises the sharing contract, database persistence and vote behavior without GPU work.
