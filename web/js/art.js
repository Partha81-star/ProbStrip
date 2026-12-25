// Line illustrations for each imaging workflow. Teal marks what a model maps,
// amber marks uncertainty, red marks a flagged finding, matching the scene.

const T = "#3FD0C9";
const A = "#F2A541";
const R = "#FF8A94";
const BONE = "#C9D8DF";

const ART = {
  retina: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <defs><radialGradient id="art-fundus" cx="62%" cy="46%" r="62%">
        <stop offset="0" stop-color="#5a3322"/><stop offset=".7" stop-color="#2a160f"/><stop offset="1" stop-color="#120a08"/>
      </radialGradient></defs>
      <circle cx="80" cy="50" r="45" fill="url(#art-fundus)" stroke="${T}" stroke-opacity=".35"/>
      <circle cx="101" cy="47" r="7.5" fill="#F3D9A6" opacity=".9"/>
      <g stroke="${T}" fill="none" stroke-linecap="round">
        <path stroke-width="2.2" d="M101 47C86 40 70 31 50 25M101 47C83 52 67 62 49 74"/>
        <path stroke-width="1.8" d="M101 47C104 34 108 22 113 12M101 47C106 60 108 74 106 88"/>
        <path stroke-width="1.2" d="M78 34C72 40 64 42 54 45M74 58C70 52 62 50 51 52M108 26C116 28 122 34 124 42M106 72C114 72 120 66 124 60"/>
      </g>
      <path d="M67 62C61 66 58 72 60 81" stroke="${A}" stroke-width="1.7" stroke-dasharray="2 2.6" fill="none" stroke-linecap="round"/>
    </svg>`,
  bone: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <g fill="none" stroke-linecap="round">
        <path d="M30 18C44 14 56 20 64 30L112 76C118 82 128 86 136 83" stroke="${BONE}" stroke-width="10" opacity=".78"/>
        <path d="M24 34C38 31 48 36 56 45L102 90" stroke="${BONE}" stroke-width="7" opacity=".5"/>
        <path d="M84 50l7 3-5 4 7 4" stroke="#06131C" stroke-width="2.4"/>
      </g>
      <rect x="72" y="38" width="32" height="30" rx="1.5" fill="none" stroke="${R}" stroke-width="1.7"/>
      <path d="M72 34h18" stroke="${R}" stroke-width="5" opacity=".9"/>
    </svg>`,
  chest: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <g fill="${BONE}" fill-opacity=".1" stroke="${BONE}" stroke-opacity=".6" stroke-width="1.2">
        <path d="M76 18C60 16 42 32 40 58C39 76 46 88 61 88C71 88 76 81 76 70Z"/>
        <path d="M84 18C100 16 118 32 120 58C121 76 114 88 99 88C89 88 84 81 84 70Z"/>
      </g>
      <path d="M80 10V92" stroke="${BONE}" stroke-width="3" opacity=".45"/>
      <g stroke="${BONE}" stroke-opacity=".38" stroke-width="1.4" fill="none">
        <path d="M78 28C64 26 50 32 44 42M78 40C62 38 48 44 42 54M78 52C62 50 50 56 44 66M78 64C64 62 54 68 50 76"/>
        <path d="M82 28C96 26 110 32 116 42M82 40C98 38 112 44 118 54M82 52C98 50 110 56 116 66M82 64C96 62 106 68 110 76"/>
      </g>
      <ellipse cx="103" cy="67" rx="12" ry="9" fill="${A}" opacity=".38"/>
    </svg>`,
  breast: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <defs><linearGradient id="art-us" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#3a4a53"/><stop offset="1" stop-color="#17232b"/>
      </linearGradient></defs>
      <path d="M80 6L142 88A78 78 0 0 1 18 88Z" fill="url(#art-us)" stroke="${BONE}" stroke-opacity=".3"/>
      <g stroke="${BONE}" stroke-opacity=".22" fill="none">
        <path d="M44 46A52 52 0 0 1 116 46M36 60A62 62 0 0 1 124 60M28 76A72 72 0 0 1 132 76"/>
      </g>
      <ellipse cx="82" cy="62" rx="17" ry="10.5" fill="#06131C" stroke="${T}" stroke-width="1.7"/>
      <path d="M65 62h34M82 51.5v21" stroke="${T}" stroke-width=".9" stroke-dasharray="2 2" opacity=".8"/>
    </svg>`,
  skin: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <rect x="18" y="8" width="124" height="84" rx="6" fill="#B98A6E"/>
      <path d="M68 30C84 21 102 28 104 44C106 57 97 68 84 70C70 72 58 65 56 52C55 42 60 35 68 30Z" fill="#4A2C20"/>
      <path d="M80 39C89 36 95 45 91 54C87 61 76 59 73 51Z" fill="#26150E"/>
      <path d="M92 33c5 3 8 8 7 13" stroke="#6b4030" stroke-width="3" fill="none"/>
      <path d="M68 30C84 21 102 28 104 44C106 57 97 68 84 70C70 72 58 65 56 52C55 42 60 35 68 30Z" fill="none" stroke="${T}" stroke-width="1.5" stroke-dasharray="3.5 2.5"/>
      <g stroke="#06131C" stroke-opacity=".55" stroke-width="1"><path d="M26 84h40M26 80v4M36 82v2M46 80v4M56 82v2M66 80v4"/></g>
    </svg>`,
  blood: `
    <svg viewBox="0 0 160 100" aria-hidden="true">
      <circle cx="80" cy="50" r="45" fill="#EBCBD2"/>
      <g fill="#D98896" stroke="#C26878" stroke-width="1">
        <circle cx="56" cy="34" r="9"/><circle cx="76" cy="26" r="9"/><circle cx="100" cy="32" r="9"/>
        <circle cx="50" cy="58" r="9"/><circle cx="108" cy="56" r="9"/><circle cx="66" cy="76" r="9"/>
        <circle cx="94" cy="78" r="9"/><circle cx="118" cy="38" r="8"/>
      </g>
      <g fill="#EDB9C2">
        <circle cx="56" cy="34" r="3.6"/><circle cx="76" cy="26" r="3.6"/><circle cx="100" cy="32" r="3.6"/>
        <circle cx="50" cy="58" r="3.6"/><circle cx="108" cy="56" r="3.6"/><circle cx="66" cy="76" r="3.6"/>
        <circle cx="94" cy="78" r="3.6"/><circle cx="118" cy="38" r="3.2"/>
      </g>
      <circle cx="80" cy="53" r="13" fill="#D9C6E8" stroke="#9A79BF"/>
      <path d="M72 50c3-5 8-5 9 0 2-5 8-4 8 1 0 5-5 8-9 6-4 3-9 0-8-7z" fill="#6B3FA0"/>
      <g fill="#7E57C2"><circle cx="122" cy="68" r="2"/><circle cx="40" cy="44" r="1.8"/><circle cx="86" cy="36" r="1.6"/></g>
      <circle cx="80" cy="53" r="17" fill="none" stroke="${T}" stroke-width="1.4" stroke-dasharray="3 2.5"/>
    </svg>`,
};

export const modalityArt = (id) => ART[id] || ART.retina;
