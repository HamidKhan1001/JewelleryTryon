import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { FilesetResolver, FaceLandmarker, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/+esm";

// ─── DOM References ───
const video        = document.getElementById("webcam");
const photoImg     = document.getElementById("photo-source");
const fileInput    = document.getElementById("file-input");
const overlayEl    = document.getElementById("loading-overlay");
const statusEl     = document.getElementById("loading-status");
const progressEl   = document.getElementById("progress-fill");
const carouselEl   = document.getElementById("jewelry-carousel");
const toastEl      = document.getElementById("toast");
const btnScreenshot = document.getElementById("btn-screenshot");
const btnFlip      = document.getElementById("btn-flip");
const btnUpload    = document.getElementById("btn-upload");

// ─── State ───
let faceLandmarker;
let handLandmarker;
let scene, camera, renderer;
let jewelryGroup;          // Group to hold all jewelry meshes
let lastVideoTime = -1;
let isTracking = false;
let currentCategory = "earrings";
let currentJewelryId = null;
let useFrontCamera = true;
let trackingStatusEl = null;
let isPhotoMode = false;   // true when using an uploaded photo instead of webcam
let photoLandmarks = null; // cached landmarks from photo detection
let photoHandLandmarks = null; // cached hand landmarks
let activeTrackerMode = "face"; // "face" or "hand"

// ─── Jewelry Catalog ───
// Each item maps to specific MediaPipe Face or Hand Mesh landmark indices
const JEWELRY_CATALOG = {
  earrings: [
    { id: "drop-gold",    emoji: "✨",  label: "Gold Drop",     color: 0xfbbf24, shape: "drop",   landmarks: [234, 454] },
    { id: "stud-diamond", emoji: "💎",  label: "Diamond",       color: 0xffffff, shape: "stud",   landmarks: [234, 454] },
    { id: "hoop-silver",  emoji: "⭕",  label: "Silver Hoop",   color: 0xd1d5db, shape: "hoop",   landmarks: [234, 454] },
    { id: "pearl-drop",   emoji: "🫧",  label: "Pearl",         color: 0xfef9ef, shape: "pearl",  landmarks: [234, 454] },
    { id: "ruby-stud",    emoji: "❤️",  label: "Ruby Stud",     color: 0xef4444, shape: "stud",   landmarks: [234, 454] },
    { id: "emerald",      emoji: "💚",  label: "Emerald",       color: 0x10b981, shape: "stud",   landmarks: [234, 454] },
  ],
  necklaces: [
    { id: "chain-gold",   emoji: "📿",  label: "Gold Chain",    color: 0xfbbf24, shape: "chain",  landmarks: [152] },
    { id: "pendant",      emoji: "💜",  label: "Amethyst",      color: 0xa855f7, shape: "pendant",landmarks: [152] },
    { id: "choker",       emoji: "🔗",  label: "Choker",        color: 0xd1d5db, shape: "choker", landmarks: [152] },
    { id: "heart-locket", emoji: "💖",  label: "Heart",         color: 0xf472b6, shape: "pendant",landmarks: [152] },
  ],
  "nose-rings": [
    { id: "nose-stud-gold", emoji: "🌟", label: "Gold Stud",   color: 0xfbbf24, shape: "nose-stud", landmarks: [19] },
    { id: "nose-ring",      emoji: "💫", label: "Silver Ring",  color: 0xd1d5db, shape: "nose-ring", landmarks: [19] },
    { id: "nose-diamond",   emoji: "💠", label: "Diamond",      color: 0xffffff, shape: "nose-stud", landmarks: [19] },
  ],
  rings: [
    { id: "solitaire-ring", emoji: "💍", label: "Solitaire",   color: 0xfbbf24, shape: "solitaire-ring", landmarks: [14] },
    { id: "ruby-ring",      emoji: "❤️",  label: "Ruby Ring",   color: 0xef4444, shape: "ruby-ring",      landmarks: [14] },
    { id: "emerald-ring",   emoji: "💚",  label: "Emerald Ring",color: 0x10b981, shape: "emerald-ring",   landmarks: [14] },
    { id: "gold-band",      emoji: "🟡",  label: "Gold Band",   color: 0xf59e0b, shape: "band",          landmarks: [14] }
  ],
  bracelets: [
    { id: "gold-bangle",    emoji: "🌟",  label: "Gold Bangle", color: 0xfbbf24, shape: "bangle",         landmarks: [0] },
    { id: "tennis-bracelet",emoji: "💎",  label: "Tennis Bracelet", color: 0xd1d5db, shape: "tennis",     landmarks: [0] },
    { id: "pearl-bracelet", emoji: "🫧",  label: "Pearl Bracelet",  color: 0xfffaf4, shape: "pearl-bracelet",landmarks: [0] }
  ]
};

// ─── Helper: Convert MediaPipe coords to Three.js vectors ───
function lmToVector(lm) {
  return new THREE.Vector3(
    (lm.x - 0.5) * 4,
    (lm.y - 0.5) * -2.5,
    -lm.z * 2
  );
}

// ─── 1. Initialize Three.js Scene ───
function initThree() {
  scene = new THREE.Scene();

  camera = new THREE.PerspectiveCamera(
    45, window.innerWidth / window.innerHeight, 0.1, 1000
  );
  camera.position.z = 5;

  renderer = new THREE.WebGLRenderer({
    canvas: document.getElementById("output_canvas"),
    alpha: true,       // Transparent background to show webcam
    antialias: true,
  });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;

  // Initialize PMREM generator with RoomEnvironment for high realism reflections
  const pmremGenerator = new THREE.PMREMGenerator(renderer);
  pmremGenerator.compileEquirectangularShader();
  const roomEnv = new RoomEnvironment(renderer);
  const envTexture = pmremGenerator.fromScene(roomEnv, 0.04).texture;
  scene.environment = envTexture;
  roomEnv.dispose();
  pmremGenerator.dispose();

  // Lighting rig for realistic jewelry reflections
  const ambientLight = new THREE.AmbientLight(0xffffff, 1.4);
  scene.add(ambientLight);

  const keyLight = new THREE.DirectionalLight(0xfff4e6, 2.5);
  keyLight.position.set(2, 5, 5);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xe0e7ff, 1.0);
  fillLight.position.set(-3, 2, 3);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xc084fc, 0.8);
  rimLight.position.set(0, -2, -3);
  scene.add(rimLight);

  // Main group to hold all jewelry objects
  jewelryGroup = new THREE.Group();
  scene.add(jewelryGroup);
}

// ─── 2. Create Jewelry 3D Meshes ───
function createJewelryMesh(item) {
  const group = new THREE.Group();
  
  // Premium polished metal material
  const mat = new THREE.MeshStandardMaterial({
    color: item.color,
    metalness: 0.95,
    roughness: 0.06,
    envMapIntensity: 2.5,
  });

  // Premium refractive gemstone material
  const matGem = new THREE.MeshPhysicalMaterial({
    color: item.color,
    metalness: 0.0,
    roughness: 0.02,
    transmission: 0.9,
    thickness: 0.8,
    ior: item.id.includes("diamond") || item.id.includes("solitaire") || item.id.includes("tennis") ? 2.4 : item.id.includes("ruby") ? 1.76 : item.id.includes("emerald") ? 1.58 : 2.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.0,
    opacity: 1.0,
    transparent: true,
    envMapIntensity: 3.0,
  });

  switch (item.shape) {
    case "stud": {
      const gem = new THREE.Mesh(new THREE.IcosahedronGeometry(0.055, 0), matGem);
      group.add(gem);
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(0.045, 0.045, 0.015, 16),
        mat
      );
      base.position.y = -0.035;
      group.add(base);

      // 4 metal prongs holding the stud gem
      for (let i = 0; i < 4; i++) {
        const angle = (i / 4) * Math.PI * 2;
        const prong = new THREE.Mesh(
          new THREE.CylinderGeometry(0.006, 0.006, 0.05, 8),
          mat
        );
        prong.position.set(Math.cos(angle) * 0.045, -0.01, Math.sin(angle) * 0.045);
        prong.rotation.z = -Math.cos(angle) * 0.2;
        prong.rotation.x = Math.sin(angle) * 0.2;
        group.add(prong);
      }
      break;
    }
    case "drop": {
      const post = new THREE.Mesh(
        new THREE.CylinderGeometry(0.008, 0.008, 0.06, 8),
        mat
      );
      post.position.y = -0.03;
      group.add(post);

      const loop = new THREE.Mesh(
        new THREE.TorusGeometry(0.02, 0.005, 8, 16),
        mat
      );
      loop.position.y = -0.07;
      group.add(loop);

      const drop = new THREE.Mesh(new THREE.IcosahedronGeometry(0.045, 0), matGem);
      drop.scale.set(0.8, 1.3, 0.8);
      drop.position.y = -0.12;
      group.add(drop);

      const bail = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.03, 0.015, 8),
        mat
      );
      bail.position.y = -0.095;
      group.add(bail);
      break;
    }
    case "hoop": {
      const torusGeo = new THREE.TorusGeometry(0.08, 0.014, 12, 48);
      const hoop = new THREE.Mesh(torusGeo, mat);
      hoop.rotation.y = Math.PI / 2;
      hoop.position.y = -0.05;
      group.add(hoop);
      break;
    }
    case "pearl": {
      const pearl = new THREE.Mesh(
        new THREE.SphereGeometry(0.042, 24, 24),
        new THREE.MeshPhysicalMaterial({
          color: 0xfffaf2,
          metalness: 0.0,
          roughness: 0.12,
          sheen: 1.0,
          sheenColor: new THREE.Color(0xfff0e4),
          clearcoat: 1.0,
          clearcoatRoughness: 0.05,
          envMapIntensity: 2.0,
        })
      );
      pearl.position.y = -0.03;
      group.add(pearl);
      const wire = new THREE.Mesh(
        new THREE.CylinderGeometry(0.006, 0.006, 0.06, 8), mat
      );
      wire.position.y = -0.06;
      group.add(wire);
      const pearlDrop = pearl.clone();
      pearlDrop.scale.setScalar(0.75);
      pearlDrop.position.y = -0.11;
      group.add(pearlDrop);
      break;
    }
    case "chain": {
      // Detailed linked necklace chain
      for (let i = -12; i <= 12; i++) {
        const angle = (i / 12) * Math.PI * 0.32;
        const x = Math.sin(angle) * 0.55;
        const y = Math.cos(angle) * 0.22 - 0.28;
        
        const link = new THREE.Mesh(
          new THREE.TorusGeometry(0.02, 0.006, 6, 12),
          mat
        );
        link.position.set(x, y, 0);
        link.rotation.z = angle + Math.PI / 2;
        if (i % 2 === 0) {
          link.rotation.y = Math.PI / 3;
        } else {
          link.rotation.y = -Math.PI / 3;
        }
        group.add(link);
      }
      break;
    }
    case "pendant": {
      // Chain arc
      for (let i = -10; i <= 10; i++) {
        const angle = (i / 10) * Math.PI * 0.28;
        const x = Math.sin(angle) * 0.5;
        const y = Math.cos(angle) * 0.18 - 0.22;
        
        const link = new THREE.Mesh(
          new THREE.TorusGeometry(0.015, 0.004, 6, 12),
          mat
        );
        link.position.set(x, y, 0);
        link.rotation.z = angle + Math.PI / 2;
        if (i % 2 === 0) link.rotation.y = Math.PI / 3;
        group.add(link);
      }
      
      const bail = new THREE.Mesh(
        new THREE.TorusGeometry(0.02, 0.006, 6, 12),
        mat
      );
      bail.position.y = -0.32;
      group.add(bail);

      const gem = new THREE.Mesh(new THREE.IcosahedronGeometry(0.065, 0), matGem);
      gem.position.y = -0.38;
      group.add(gem);

      for (let i = 0; i < 4; i++) {
        const angle = (i / 4) * Math.PI * 2;
        const prong = new THREE.Mesh(
          new THREE.CylinderGeometry(0.006, 0.006, 0.04, 8),
          mat
        );
        prong.position.set(Math.cos(angle) * 0.05, -0.38, Math.sin(angle) * 0.05);
        group.add(prong);
      }
      break;
    }
    case "choker": {
      const chokerGeo = new THREE.TorusGeometry(0.38, 0.018, 12, 64, Math.PI);
      const choker = new THREE.Mesh(chokerGeo, mat);
      choker.rotation.z = Math.PI;
      choker.position.y = -0.15;
      group.add(choker);
      break;
    }
    case "nose-stud": {
      const stud = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.028, 0), matGem
      );
      group.add(stud);
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.02, 0.01, 8), mat
      );
      base.position.z = -0.015;
      base.rotation.x = Math.PI / 2;
      group.add(base);
      break;
    }
    case "nose-ring": {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.038, 0.007, 8, 24, Math.PI * 1.6),
        mat
      );
      ring.rotation.y = Math.PI / 2;
      ring.position.set(0.01, -0.01, 0);
      group.add(ring);
      break;
    }

    // ─── HAND JEWELRY ───
    case "solitaire-ring":
    case "ruby-ring":
    case "emerald-ring": {
      // Ring band torus
      const ringGeo = new THREE.TorusGeometry(0.11, 0.015, 12, 48);
      const band = new THREE.Mesh(ringGeo, mat);
      band.rotation.x = Math.PI / 2;
      group.add(band);

      // Bezel setting
      const bezel = new THREE.Mesh(
        new THREE.CylinderGeometry(0.035, 0.025, 0.03, 16),
        mat
      );
      bezel.position.y = 0.12;
      group.add(bezel);

      // Gemstone
      const gem = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.045, 0),
        matGem
      );
      gem.position.y = 0.145;
      group.add(gem);

      // 4 prongs
      for (let i = 0; i < 4; i++) {
        const angle = (i / 4) * Math.PI * 2 + Math.PI / 4;
        const prong = new THREE.Mesh(
          new THREE.CylinderGeometry(0.005, 0.005, 0.04, 8),
          mat
        );
        prong.position.set(Math.cos(angle) * 0.035, 0.14, Math.sin(angle) * 0.035);
        prong.rotation.z = -Math.cos(angle) * 0.25;
        prong.rotation.x = Math.sin(angle) * 0.25;
        group.add(prong);
      }

      // Side diamonds
      if (item.shape === "ruby-ring" || item.shape === "emerald-ring") {
        const sideGemMat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff,
          metalness: 0.0,
          roughness: 0.02,
          transmission: 0.9,
          ior: 2.4,
          clearcoat: 1.0,
        });
        
        const sideGemLeft = new THREE.Mesh(new THREE.IcosahedronGeometry(0.018, 0), sideGemMat);
        sideGemLeft.position.set(-0.06, 0.1, 0);
        group.add(sideGemLeft);

        const sideGemRight = sideGemLeft.clone();
        sideGemRight.position.x = 0.06;
        group.add(sideGemRight);
      }
      break;
    }
    case "band": {
      const bandGeo = new THREE.TorusGeometry(0.11, 0.022, 10, 48);
      const band = new THREE.Mesh(bandGeo, mat);
      band.rotation.x = Math.PI / 2;
      group.add(band);
      break;
    }
    case "bangle": {
      const bangleGeo = new THREE.TorusGeometry(0.35, 0.025, 12, 64);
      const bangle = new THREE.Mesh(bangleGeo, mat);
      bangle.rotation.x = Math.PI / 2;
      group.add(bangle);
      break;
    }
    case "tennis": {
      const radius = 0.35;
      const count = 28;
      
      const gemMat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        metalness: 0.0,
        roughness: 0.02,
        transmission: 0.9,
        thickness: 0.5,
        ior: 2.4,
        clearcoat: 1.0,
        envMapIntensity: 2.5
      });

      for (let i = 0; i < count; i++) {
        const angle = (i / count) * Math.PI * 2;
        const x = Math.cos(angle) * radius;
        const z = Math.sin(angle) * radius;

        const bezel = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.02, 0.035), mat);
        bezel.position.set(x, 0, z);
        bezel.rotation.y = -angle;
        group.add(bezel);

        const gem = new THREE.Mesh(new THREE.IcosahedronGeometry(0.020, 0), gemMat);
        gem.position.set(x, 0.015, z);
        gem.rotation.y = -angle;
        group.add(gem);
      }
      break;
    }
    case "pearl-bracelet": {
      const radius = 0.35;
      const count = 20;

      const pearlMat = new THREE.MeshPhysicalMaterial({
        color: 0xfffaf4,
        metalness: 0.0,
        roughness: 0.15,
        sheen: 1.0,
        sheenColor: new THREE.Color(0xfff0e4),
        clearcoat: 1.0,
        clearcoatRoughness: 0.05,
        envMapIntensity: 2.0,
      });

      for (let i = 0; i < count; i++) {
        const angle = (i / count) * Math.PI * 2;
        const x = Math.cos(angle) * radius;
        const z = Math.sin(angle) * radius;

        const pearl = new THREE.Mesh(new THREE.SphereGeometry(0.034, 18, 18), pearlMat);
        pearl.position.set(x, 0, z);
        group.add(pearl);
      }
      break;
    }
  }

  group.visible = false;
  return group;
}

// ─── 3. Build UI Carousel ───
function buildCarousel(category) {
  carouselEl.innerHTML = "";
  const items = JEWELRY_CATALOG[category] || [];
  items.forEach((item, index) => {
    const el = document.createElement("button");
    el.className = "jewelry-item";
    el.setAttribute("aria-label", item.label);
    el.dataset.id = item.id;
    el.innerHTML = `
      <span class="jewel-emoji">${item.emoji}</span>
      <span class="jewel-label">${item.label}</span>
    `;
    el.addEventListener("click", () => selectJewelry(item.id, category));
    el.style.animation = `fadeSlideUp 0.35s ease ${index * 0.06}s both`;
    carouselEl.appendChild(el);
  });
}

// ─── 4. Select Jewelry ───
function selectJewelry(id, category) {
  if (currentJewelryId === id) {
    currentJewelryId = null;
    clearJewelry();
    document.querySelectorAll(".jewelry-item").forEach(el => el.classList.remove("selected"));
    showToast("Jewelry removed");
    return;
  }

  currentJewelryId = id;
  const items = JEWELRY_CATALOG[category];
  const item = items.find(j => j.id === id);
  if (!item) return;

  clearJewelry();

  item.landmarks.forEach(lmIndex => {
    const mesh = createJewelryMesh(item);
    mesh.userData.landmarkIndex = lmIndex;
    mesh.userData.itemData = item;
    jewelryGroup.add(mesh);
  });

  document.querySelectorAll(".jewelry-item").forEach(el => {
    el.classList.toggle("selected", el.dataset.id === id);
  });

  showToast(`${item.label} selected`);

  if (isPhotoMode) renderPhotoJewelry();
}

function clearJewelry() {
  while (jewelryGroup.children.length > 0) {
    const child = jewelryGroup.children[0];
    jewelryGroup.remove(child);
    child.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose());
        else obj.material.dispose();
      }
    });
  }
}

// ─── 5. Category Tabs ───
document.querySelectorAll(".cat-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    const cat = tab.dataset.category;
    if (cat === currentCategory) return;
    currentCategory = cat;
    currentJewelryId = null;
    clearJewelry();

    document.querySelectorAll(".cat-tab").forEach(t => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");

    // Toggle active tracker mode based on category
    if (cat === "rings" || cat === "bracelets") {
      activeTrackerMode = "hand";
    } else {
      activeTrackerMode = "face";
    }

    // Force refresh tracking label
    isTracking = null;
    setTrackingActive(false);

    buildCarousel(cat);

    // If in photo mode, immediately trigger redetection on the photo
    if (isPhotoMode) {
      photoLandmarks = null;
      photoHandLandmarks = null;
      detectOnPhoto();
    }
  });
});

// ─── 6. Start Camera ───
async function startCamera() {
  updateLoadingProgress(60, "Accessing camera…");
  const constraints = {
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      facingMode: useFrontCamera ? "user" : "environment",
    },
  };

  try {
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await new Promise(resolve => {
      video.addEventListener("loadeddata", resolve, { once: true });
    });
    updateLoadingProgress(100, "Ready!");
    setTimeout(() => overlayEl.classList.add("hidden"), 400);
    addTrackingStatusIndicator();
    predictLoop();
  } catch (err) {
    console.warn("Camera access failed:", err);
    showCameraFallback(err.message);
  }
}

// ─── 6b. Camera Fallback — show upload prompt ───
function showCameraFallback(errorMsg) {
  updateLoadingProgress(100, "");
  statusEl.textContent = "";

  const loaderContent = document.querySelector(".loader-content");
  const progressTrack = loaderContent.querySelector(".progress-track");
  if (progressTrack) progressTrack.remove();

  const fallbackDiv = document.createElement("div");
  fallbackDiv.className = "fallback-actions";
  fallbackDiv.innerHTML = `
    <p class="loader-status">No camera found — upload a photo instead!</p>
    <button class="fallback-btn" id="fallback-upload-btn">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="17 8 12 3 7 8"/>
        <line x1="12" y1="3" x2="12" y2="15"/>
      </svg>
      Upload a Face/Hand Photo
    </button>
    <p class="fallback-hint">Works with any selfie or hand photo</p>
  `;
  loaderContent.appendChild(fallbackDiv);

  document.getElementById("fallback-upload-btn").addEventListener("click", () => {
    fileInput.click();
  });
}

// ─── 6c. Handle Photo Upload ───
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async (evt) => {
    isPhotoMode = true;
    video.classList.add("hidden");
    photoImg.classList.add("active");
    photoImg.src = evt.target.result;

    await new Promise(resolve => {
      photoImg.addEventListener("load", resolve, { once: true });
    });

    overlayEl.classList.add("hidden");
    if (!trackingStatusEl) addTrackingStatusIndicator();

    detectOnPhoto();
  };
  reader.readAsDataURL(file);
});

async function detectOnPhoto() {
  try {
    const filesetResolver = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
    );

    if (activeTrackerMode === "face") {
      const imageLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "IMAGE",
        numFaces: 1,
      });

      const results = imageLandmarker.detect(photoImg);
      imageLandmarker.close();

      if (results.faceLandmarks && results.faceLandmarks.length > 0) {
        photoLandmarks = results.faceLandmarks[0];
        photoHandLandmarks = null;
        setTrackingActive(true);
        showToast("Face detected! Select jewelry to try on");
        renderPhotoJewelry();
      } else {
        photoLandmarks = null;
        setTrackingActive(false);
        showToast("No face found — try a clearer photo");
      }
    } else {
      const imageHandLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "IMAGE",
        numHands: 1,
      });

      const results = imageHandLandmarker.detect(photoImg);
      imageHandLandmarker.close();

      if (results.landmarks && results.landmarks.length > 0) {
        photoHandLandmarks = results.landmarks[0];
        photoLandmarks = null;
        setTrackingActive(true);
        showToast("Hand detected! Select jewelry to try on");
        renderPhotoJewelry();
      } else {
        photoHandLandmarks = null;
        setTrackingActive(false);
        showToast("No hand found — try a clearer photo");
      }
    }
  } catch (err) {
    console.error("Photo detection failed:", err);
    showToast("Detection error: " + err.message);
  }
}

// ─── 6d. Update Jewelry Positions ───
function updateJewelry(landmarks, trackerMode, useLerp = false) {
  if (!landmarks) return;

  if (trackerMode === "face") {
    jewelryGroup.children.forEach(mesh => {
      const lmIdx = mesh.userData.landmarkIndex;
      const lm = landmarks[lmIdx];
      if (!lm) return;

      const x = (lm.x - 0.5) * 4;
      const y = (lm.y - 0.5) * -2.5;
      const z = -lm.z * 2;

      const targetPos = new THREE.Vector3(x, y, z);
      if (useLerp) {
        mesh.position.lerp(targetPos, 0.35);
      } else {
        mesh.position.copy(targetPos);
      }
      mesh.rotation.set(0, 0, 0); // Face items are generally flat aligned
      mesh.scale.set(1, 1, 1);
      mesh.visible = true;
    });
  } else if (trackerMode === "hand") {
    jewelryGroup.children.forEach(mesh => {
      const item = mesh.userData.itemData;
      if (!item) return;

      if (item.shape === "bangle" || item.shape === "tennis" || item.shape === "pearl-bracelet") {
        // Bracelet positioning (Wrist landmark 0)
        const wrist = lmToVector(landmarks[0]);
        const indexMcp = lmToVector(landmarks[5]);
        const pinkyMcp = lmToVector(landmarks[17]);

        const palmCenter = new THREE.Vector3().addVectors(indexMcp, pinkyMcp).multiplyScalar(0.5);
        const armDir = new THREE.Vector3().subVectors(palmCenter, wrist).normalize();

        // Position slightly above the wrist bone
        const targetPos = new THREE.Vector3().addScaledVector(armDir, -0.06).add(wrist);

        // Orthonormal basis for wrist orientation
        const dir_y = armDir.clone();
        const temp_x = new THREE.Vector3().subVectors(pinkyMcp, indexMcp).normalize();
        const dir_z = new THREE.Vector3().crossVectors(dir_y, temp_x).normalize();
        const dir_x = new THREE.Vector3().crossVectors(dir_y, dir_z).normalize();

        const m = new THREE.Matrix4();
        m.makeBasis(dir_x, dir_y, dir_z);
        const targetQuat = new THREE.Quaternion().setFromRotationMatrix(m);

        if (useLerp) {
          mesh.position.lerp(targetPos, 0.35);
          mesh.quaternion.slerp(targetQuat, 0.35);
        } else {
          mesh.position.copy(targetPos);
          mesh.quaternion.copy(targetQuat);
        }

        const handWidth = indexMcp.distanceTo(pinkyMcp);
        const braceletScale = (handWidth * 1.15) / 0.7; // Base diameter is 0.7 (radius 0.35)
        mesh.scale.setScalar(braceletScale);
        mesh.visible = true;
      } else {
        // Ring positioning (Ring finger knuckle 13 to middle joint 14)
        const mcp = lmToVector(landmarks[13]);
        const pip = lmToVector(landmarks[14]);
        const indexMcp = lmToVector(landmarks[5]);
        const pinkyMcp = lmToVector(landmarks[17]);

        // Place at midpoint
        const targetPos = new THREE.Vector3().addVectors(mcp, pip).multiplyScalar(0.5);

        // Orthonormal basis for finger orientation
        const dir_y = new THREE.Vector3().subVectors(pip, mcp).normalize();
        const temp_x = new THREE.Vector3().subVectors(pinkyMcp, indexMcp).normalize();
        const dir_z = new THREE.Vector3().crossVectors(dir_y, temp_x).normalize();
        const dir_x = new THREE.Vector3().crossVectors(dir_y, dir_z).normalize();

        const m = new THREE.Matrix4();
        m.makeBasis(dir_x, dir_y, dir_z);
        const targetQuat = new THREE.Quaternion().setFromRotationMatrix(m);

        if (useLerp) {
          mesh.position.lerp(targetPos, 0.35);
          mesh.quaternion.slerp(targetQuat, 0.35);
        } else {
          mesh.position.copy(targetPos);
          mesh.quaternion.copy(targetQuat);
        }

        const fingerLen = mcp.distanceTo(pip);
        const ringScale = (fingerLen * 0.72) / 0.24; // Base diameter is 0.24 (radius 0.11 * 2 + torus tube)
        mesh.scale.setScalar(ringScale);
        mesh.visible = true;
      }
    });
  }
}

function renderPhotoJewelry() {
  if (activeTrackerMode === "face" && photoLandmarks) {
    updateJewelry(photoLandmarks, "face", false);
  } else if (activeTrackerMode === "hand" && photoHandLandmarks) {
    updateJewelry(photoHandLandmarks, "hand", false);
  }
  renderer.render(scene, camera);
}

// Wire up the top-bar upload button
btnUpload.addEventListener("click", () => {
  fileInput.click();
});

// ─── 7. Load MediaPipe AI Models ───
async function loadModels() {
  try {
    updateLoadingProgress(10, "Downloading AI vision module…");

    const filesetResolver = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
    );

    updateLoadingProgress(25, "Loading face & hand tracking models…");

    const [faceModel, handModel] = await Promise.all([
      FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
      }),
      HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
      })
    ]);

    faceLandmarker = faceModel;
    handLandmarker = handModel;

    updateLoadingProgress(55, "AI models loaded ✓");
    await startCamera();
  } catch (err) {
    console.error("Failed to load AI models:", err);
    statusEl.textContent = `Error loading AI model: ${err.message}`;
    statusEl.style.color = "#f87171";
    progressEl.style.background = "#f87171";
  }
}

// ─── 8. Real-Time Prediction Loop ───
function predictLoop() {
  const startTimeMs = performance.now();

  if (lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;

    if (activeTrackerMode === "face" && faceLandmarker) {
      const results = faceLandmarker.detectForVideo(video, startTimeMs);
      if (results.faceLandmarks && results.faceLandmarks.length > 0) {
        setTrackingActive(true);
        updateJewelry(results.faceLandmarks[0], "face", true);
      } else {
        setTrackingActive(false);
        jewelryGroup.children.forEach(mesh => {
          mesh.visible = false;
        });
      }
    } else if (activeTrackerMode === "hand" && handLandmarker) {
      const results = handLandmarker.detectForVideo(video, startTimeMs);
      if (results.landmarks && results.landmarks.length > 0) {
        setTrackingActive(true);
        updateJewelry(results.landmarks[0], "hand", true);
      } else {
        setTrackingActive(false);
        jewelryGroup.children.forEach(mesh => {
          mesh.visible = false;
        });
      }
    }
  }

  renderer.render(scene, camera);
  requestAnimationFrame(predictLoop);
}

// ─── 9. Tracking Status Indicator ───
function addTrackingStatusIndicator() {
  trackingStatusEl = document.createElement("div");
  trackingStatusEl.className = "tracking-status";
  trackingStatusEl.innerHTML = `
    <span class="tracking-dot" id="tracking-dot"></span>
    <span id="tracking-label">Searching for face…</span>
  `;
  document.getElementById("ar-container").appendChild(trackingStatusEl);
}

function setTrackingActive(active) {
  isTracking = active;
  const dot = document.getElementById("tracking-dot");
  const label = document.getElementById("tracking-label");
  if (!dot || !label) return;

  const entity = activeTrackerMode === "face" ? "face" : "hand";

  if (active) {
    dot.classList.remove("no-face");
    label.textContent = activeTrackerMode === "face" ? "Face tracked" : "Hand tracked";
  } else {
    dot.classList.add("no-face");
    label.textContent = activeTrackerMode === "face" ? "Searching for face…" : "Searching for hand…";
  }
}

// ─── 10. Screenshot ───
btnScreenshot.addEventListener("click", () => {
  const flash = document.createElement("div");
  flash.className = "screenshot-flash";
  document.body.appendChild(flash);
  flash.addEventListener("animationend", () => flash.remove());

  const compositeCanvas = document.createElement("canvas");
  compositeCanvas.width = video.videoWidth;
  compositeCanvas.height = video.videoHeight;
  const ctx = compositeCanvas.getContext("2d");

  ctx.save();
  ctx.translate(compositeCanvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, compositeCanvas.width, compositeCanvas.height);
  ctx.restore();

  renderer.render(scene, camera);
  ctx.drawImage(renderer.domElement, 0, 0, compositeCanvas.width, compositeCanvas.height);

  const link = document.createElement("a");
  link.download = `tryongems-${Date.now()}.png`;
  link.href = compositeCanvas.toDataURL("image/png");
  link.click();

  showToast("Screenshot saved ✓");
});

// ─── 11. Flip Camera ───
btnFlip.addEventListener("click", async () => {
  useFrontCamera = !useFrontCamera;
  const tracks = video.srcObject?.getTracks();
  tracks?.forEach(t => t.stop());

  video.style.transform = useFrontCamera ? "scaleX(-1)" : "scaleX(1)";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: useFrontCamera ? "user" : "environment",
      },
    });
    video.srcObject = stream;
    showToast(useFrontCamera ? "Front camera" : "Rear camera");
  } catch (err) {
    showToast("Camera switch failed");
    console.error(err);
  }
});

// ─── 12. Toast Helper ───
function showToast(message) {
  toastEl.textContent = message;
  toastEl.classList.remove("hidden");
  clearTimeout(toastEl._timeout);
  toastEl._timeout = setTimeout(() => toastEl.classList.add("hidden"), 2200);
}

// ─── 13. Loading Progress Helper ───
function updateLoadingProgress(pct, msg) {
  progressEl.style.width = `${pct}%`;
  if (msg) statusEl.textContent = msg;
}

// ─── 14. Responsive Resize ───
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ─── Boot ───
initThree();
buildCarousel("earrings");
loadModels();
