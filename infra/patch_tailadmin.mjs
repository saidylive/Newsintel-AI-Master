#!/usr/bin/env node
// Patches TailAdmin's App.tsx and AppSidebar to include NewsIntel routes + nav items.
// Usage: node infra/patch_tailadmin.mjs <frontend-dir>
import fs from "fs";
import path from "path";

const frontendDir = process.argv[2];
if (!frontendDir) {
  console.error("Usage: node patch_tailadmin.mjs <frontend-dir>");
  process.exit(1);
}

// ── 1. Patch App.tsx ──────────────────────────────────────────────────────────

const appPath = path.join(frontendDir, "src", "App.tsx");
if (!fs.existsSync(appPath)) {
  console.warn("⚠  src/App.tsx not found — skipping route patch");
} else {
  let app = fs.readFileSync(appPath, "utf8");

  const IMPORTS = `
// NewsIntel dashboards
import Overview from "./newsintel/pages/Overview";
import AccidentDashboard from "./newsintel/pages/AccidentDashboard";
import CrimeDashboard from "./newsintel/pages/CrimeDashboard";
import DisasterDashboard from "./newsintel/pages/DisasterDashboard";`;

  const ROUTES = `
          {/* NewsIntel */}
          <Route path="/newsintel" element={<Overview />} />
          <Route path="/newsintel/accidents" element={<AccidentDashboard />} />
          <Route path="/newsintel/crime" element={<CrimeDashboard />} />
          <Route path="/newsintel/disasters" element={<DisasterDashboard />} />`;

  // Add imports before the default export
  if (!app.includes("newsintel/pages/Overview")) {
    app = app.replace(
      /^(export default function App)/m,
      `${IMPORTS}\n\n$1`
    );
    console.log("✓  Added NewsIntel imports to App.tsx");
  } else {
    console.log("✓  App.tsx imports already present");
  }

  // Insert routes inside the AppLayout route block — after the first index route
  if (!app.includes("/newsintel")) {
    // Try to insert after the Home route (index route)
    app = app.replace(
      /(<Route\s+index\s+path="\/"\s+element=\{[^}]+\}\s*\/>)/,
      `$1${ROUTES}`
    );
    if (!app.includes("/newsintel")) {
      // Fallback: insert before the closing </Routes>
      app = app.replace(
        /<\/Routes>/,
        `${ROUTES}\n        </Routes>`
      );
    }
    console.log("✓  Added NewsIntel routes to App.tsx");
  } else {
    console.log("✓  App.tsx routes already present");
  }

  fs.writeFileSync(appPath, app, "utf8");
}

// ── 2. Patch sidebar navigation ───────────────────────────────────────────────

// TailAdmin sidebar is typically in one of these locations
const sidebarCandidates = [
  "src/layout/AppSidebar.tsx",
  "src/components/layout/AppSidebar.tsx",
  "src/components/AppSidebar.tsx",
  "src/components/ui/sidebar/AppSidebar.tsx",
];

const NAV_SECTION = `
  // NewsIntel nav group
  {
    name: "NewsIntel",
    icon: (
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
        stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round"
        className="size-5">
        <path d="M4 22h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16a2 2 0 0 1-2 2Zm0 0a2 2 0 0 1-2-2v-9c0-1.1.9-2 2-2h2" />
        <path d="M18 14h-8M15 18h-5M10 6h8v4h-8z" />
      </svg>
    ),
    subItems: [
      { name: "Overview", path: "/newsintel" },
      { name: "Accidents", path: "/newsintel/accidents" },
      { name: "Crime", path: "/newsintel/crime" },
      { name: "Disasters", path: "/newsintel/disasters" },
    ],
  },`;

let sidebarPath = null;
for (const candidate of sidebarCandidates) {
  const p = path.join(frontendDir, candidate);
  if (fs.existsSync(p)) {
    sidebarPath = p;
    break;
  }
}

if (!sidebarPath) {
  console.warn("⚠  AppSidebar.tsx not found — adding nav items manually:");
  console.log("   Add these routes to your sidebar navigation:");
  console.log('   { name: "Overview",   path: "/newsintel" }');
  console.log('   { name: "Accidents",  path: "/newsintel/accidents" }');
  console.log('   { name: "Crime",      path: "/newsintel/crime" }');
  console.log('   { name: "Disasters",  path: "/newsintel/disasters" }');
} else {
  let sidebar = fs.readFileSync(sidebarPath, "utf8");
  if (!sidebar.includes("/newsintel")) {
    // Try inserting before the last item in the nav array (before the final closing `]`)
    // Look for `navItems` or `menuItems` array definition
    const arrayMatch = sidebar.match(/const\s+(navItems|menuItems|navGroups|navigationItems)\s*[=:]/);
    if (arrayMatch) {
      // Insert the section before the closing `];` of the array
      sidebar = sidebar.replace(
        /(\];[\s\n]*(?:export|return))/,
        `${NAV_SECTION}\n$1`
      );
      console.log(`✓  Added NewsIntel nav section to ${path.basename(sidebarPath)}`);
    } else {
      console.warn(`⚠  Could not auto-patch ${path.basename(sidebarPath)} — add nav items manually`);
    }
    fs.writeFileSync(sidebarPath, sidebar, "utf8");
  } else {
    console.log(`✓  ${path.basename(sidebarPath)} already has NewsIntel nav`);
  }
}

console.log("\n✅  TailAdmin patch complete");
