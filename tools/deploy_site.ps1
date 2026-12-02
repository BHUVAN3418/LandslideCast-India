# Publish the site/ folder to Cloudflare Pages (project: landslidecast-india).
# Needs Node.js. Wrangler asks you to sign in to Cloudflare the first time.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Copy-Item "$root\project\india\dashboard\LandslideCast_India.html" "$root\site\dashboard.html" -Force
Copy-Item "$root\reports\india\LandslideCast_India_Report.pdf" "$root\site\" -Force
Copy-Item "$root\reports\ieee\LandslideCast_IEEE.pdf" "$root\site\" -Force
Copy-Item "$root\reports\presentation\LandslideCast_India_Viva_Slides.pdf" "$root\site\" -Force
npx --yes wrangler@4 pages deploy "$root\site" --project-name landslidecast-india --branch main --commit-dirty=true
