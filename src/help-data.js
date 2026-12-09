// Authentic 1996 Y.A.A.C. v1.1 WinHelp topics faithfully transcribed from YAAC.HLP & YAAC.DOC
// (Copyright 1996 David Bollinger, all original shareware prose and details preserved).

export const HELP_TOPICS = Object.freeze([
  Object.freeze({
    id: 'contents',
    title: 'Contents',
    sections: [
      {
        heading: 'Y.A.A.C. Version 1.1 — Yet Another Asteroids* Clone',
        body: [
          'Pronounced "YAK". Copyright © 1996 David Bollinger. All Rights Reserved. (*"Asteroids" is a trademark of Atari.)',
          'Y.A.A.C. combines the classic space-shooter formula with 32-angle 3D raytraced sprites, a three-system energy model (Engines, Weapons, Shields), over thirty collectible upgrades and hazards, three aggressive alien hunters, stackable special waves, 8-channel WaveMix digital sound effects, and an original MIDI soundtrack.',
          'Select any topic below to explore the original 1996 manual:',
        ],
        links: [
          'playing',
          'bonuses',
          'badguys',
          'waves',
          'menus',
          'registration',
          'history',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'playing',
    title: 'Controls & Display',
    sections: [
      {
        heading: 'Flying Your Ship ("SPARKY")',
        body: [
          'Press any key or click the title screen (or choose Game → New, Ctrl+N) to begin at Wave 1 with 3 reserve ships.',
          'Default Keyboard Controls (customizable via Options → Keyboard...):',
          '• Left Arrow — Rotate Counter-Clockwise (32 angles, 11.25°/step)\n• Right Arrow — Rotate Clockwise\n• Up Arrow — Thrust forward (consumes Engines energy)\n• Space — Fire weapons (consumes Weapons energy)\n• Shift — Activate Shields (consumes Shields energy)\n• H — Hyperspace jump to a random location\n• F3 — Pause (press any key or click to resume)',
        ],
      },
      {
        heading: 'Status & Energy Gauges',
        body: [
          'SCORE shows your current points. Below it sit three vertical energy gauges (each starting at 50 of 100 maximum):',
          '• E (Red) — Engines energy (3 per thrust tick)\n• W (Green) — Weapons energy (6 per volley)\n• S (Blue) — Shields energy (3 per shield tick)',
          'Each system recharges continuously (+1/tick normally, +2/tick with Rapid Recharge). If a gauge drops below a system’s activation cost, that system is temporarily unavailable until enough energy recharges. SHIPS LEFT and WAVE sit beneath the gauges, and the bottom message panel reports bonuses, special waves, and your Marksmanship Rating.',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'bonuses',
    title: 'Bonuses & PowerUps',
    sections: [
      {
        heading: 'Collectible Diamonds',
        body: [
          'Blasting asteroids releases pulsing diamond bonuses that drift with the rock’s momentum and expire after (100 − Wave) ticks (minimum 10). Any bonus also carries a 1-in-50 chance of awarding an Extra Ship!',
          '• Engine Bonuses (Red): Engines Recharged, Engine PowerUp (+5 max up to 100), Turbo Engines (2× thrust for 300 ticks), Rapid/Normal Engine Recharge, Friction Decrease/Increase, Auto-Braking On/Off, and Recoil Dampers Enabled/Disabled.',
          '• Weapon Bonuses (Green): Weapons Recharged, Weapon PowerUp (+5 max), Single / Double / Triple Fire, Side Guns On/Off, Tail Gun On/Off, Short / Medium / Long / Extra Long Range (10/20/30/40), Slow / Medium / Fast Speed (6/8/10), and Rapid/Normal Weapon Recharge.',
          '• Shield Bonuses (Blue): Shields Recharged, Shield PowerUp (+5 max), Destructo Shields (shatter rocks & badguys on contact) / Normal Shields, Repulsor Shield On/Off (deflects colliding objects away), and Rapid/Normal Shield Recharge.',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'badguys',
    title: 'Badguys (Aliens)',
    sections: [
      {
        heading: 'Three Aggressive Hunters',
        body: [
          'All aliens in Y.A.A.C. actively hunt Sparky rather than drifting passively. An alarm warns whenever one enters the sector, and lingering too long draws heavier reinforcements.',
          '• Badguy #1 "WIMPY" (1,000 pts) — Appears from Wave 1. Turns cautiously, keeps an 80-pixel standoff distance, and fires orange plasma bolts when lined up within range.',
          '• Badguy #2 "HEFTY" (2,000 pts) — Joins from Wave 5+. Turns at double speed, charges with double-thrust bursts when locked on, and fires rapidly at close quarters.',
          '• Badguy #3 "MINER" (1,500 pts) — Joins from Wave 5+ (and swarms on every 5th wave). Tracks Sparky relentlessly while scattering long-lived glowing mines that also shatter asteroids.',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'waves',
    title: 'Waves & Scoring',
    sections: [
      {
        heading: 'Scoring & Asymmetric Rock Splits',
        body: [
          'Each wave selects one of 8 distinct 3D asteroid sets and spawns (Wave div 2) + 3 large asteroids:\n• Large (64×64) — 25 pts → splits into Medium (48) + Small (32) + Baby (24)\n• Medium (48×48) — 75 pts → splits into Small (32) + Baby (24)\n• Small (32×32) — 150 pts → splits into two Baby (24) rocks\n• Baby (24×24) — 250 pts → vaporized (1,650 pts per full large rock!)',
          'At the end of every wave, your Marksmanship Rating (hits ÷ shots fired) is reported in the status panel.',
        ],
      },
      {
        heading: 'Stackable Special Waves',
        body: [
          '• Every 3rd wave — [FAST ROCKS] (2× initial rock velocity)\n• Every 4th wave — [BABY ROCKS] (5× count, all 24×24 baby rocks)\n• Every 5th wave — [JUST MINERS] (every alien spawned is a Miner)\n• Every 11th wave — [BONUS-O-RAMA] (every rock hit drops a bonus!)',
          'Special waves combine whenever multipliers coincide — e.g. Wave 12 is [FAST ROCKS] [BABY ROCKS], Wave 15 is [FAST ROCKS] [JUST MINERS], and Wave 33 is [FAST ROCKS] [BONUS-O-RAMA].',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'menus',
    title: 'Menu Commands',
    sections: [
      {
        heading: 'Game, Window, Options & Help',
        body: [
          '• Game — New (Ctrl+N), Open... (Ctrl+O), Save (Ctrl+S), Save As... (Ctrl+A, supports browser slots and binary-compatible 1996 YSG1 .SAV files), Pause (F3), Quit (Ctrl+Q), High Scores, and Exit (Ctrl+X).',
          '• Window — Half Size (250×200), Normal Size (500×400), and Correct Aspect (restores 5:4 aspect ratio after resizing).',
          '• Options — Music / Sound... (Ctrl+V, independent toggles, 0–255 volume sliders, and fade transitions), Cheats... (Ctrl+C, unlocked once registered), Keyboard... (persists custom key bindings to YAAC.INI), and 1–5 visual detail toggles (Thrust, Fireballs, Shrapnel, Status, Starfield).',
          '• Help — Contents, Registration..., 3D WebGL Edition (2001), and About...',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'registration',
    title: 'Registration & Cheats',
    sections: [
      {
        heading: '1996 Shareware Note',
        body: [
          'In 1996, Y.A.A.C. was distributed as $10 shareware (David Bollinger, P.O. Box 894, Denair, CA 95316; CompuServe 103057,1460). Registering provided a 12-character "Magic Word" entered under Help → Registration... to unlock Options → Cheats... (per-game tuning for Energy maxima & charge rates, Friction, Auto-Braking, Recoil Dampers, Main/Side/Tail Guns, Ammunition distance & speed, and Destructo/Repulsor shields).',
          'Historical note: YAAC v1.1 validates the original 12-character Magic Word checksum (7 letters followed by 5 digits). The author warned against cheating TOO much — turning on every gun at once still beats not having the option!',
        ],
      },
    ],
  }),
  Object.freeze({
    id: 'history',
    title: "What's New in v1.1",
    sections: [
      {
        heading: 'Revision History (May 1996)',
        body: [
          'Y.A.A.C. began as a DOS programming toy, then moved to 16-bit Windows (Borland Delphi 1, Fastgraph/Windows, and Microsoft WaveMix). Version 1.1 added:',
          '• Persistent YAAC.INI settings (Music/Sound, Options, Keyboard, High Scores, Registration)\n• Recoil Dampers engine bonus & Repulsor Shield bonus\n• Direct ship-vs-alien collisions (so Destructo & Repulsor shields work on badguys!)\n• End-of-wave Marksmanship Rating\n• 8 raytraced asteroid sets, saved-game format YSG1 (backward-compatible with v1.0 YSG!), and the registered Cheats dialog.',
        ],
      },
    ],
  }),
]);
