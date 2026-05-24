// ========== LEARN PAGE SYSTEM ==========

const alphabets = [
  { label: "A", image: "assets/a.gif" },
  { label: "B", image: "assets/b.gif" },
  { label: "C", image: "assets/c.gif" },
  { label: "D", image: "assets/d.gif" },
  { label: "E", image: "assets/e.gif" },
  { label: "F", image: "assets/f.gif" },
  { label: "G", image: "assets/g.gif" },
  { label: "H", image: "assets/h.gif" },
  { label: "I", image: "assets/i.gif" },
  { label: "J", image: "assets/j.gif" },
  { label: "K", image: "assets/k.gif" },
  { label: "L", image: "assets/l.gif" },
  { label: "M", image: "assets/m.gif" },
  { label: "N", image: "assets/n.gif" },
  { label: "O", image: "assets/o.gif" },
  { label: "P", image: "assets/p.gif" },
  { label: "Q", image: "assets/q.gif" },
  { label: "R", image: "assets/r.gif" },
  { label: "S", image: "assets/s.gif" },
  { label: "T", image: "assets/t.gif" },
  { label: "U", image: "assets/u.gif" },
  { label: "V", image: "assets/v.gif" },
  { label: "W", image: "assets/w.gif" },
  { label: "X", image: "assets/x.gif" },
  { label: "Y", image: "assets/y.gif" },
  { label: "Z", image: "assets/z.gif" }
];

const phrases = [
  { label: "Hello", image: "assets/hello.gif" },
  { label: "Thank You", image: "assets/thankyou.gif" },
  { label: "Sorry", image: "assets/sorry.gif" },
  { label: "Good Morning", image: "assets/goodmorning.gif" },
  { label: "I Love You", image: "assets/iloveyou.gif" },
  { label: "Please", image: "assets/please.gif" },
  { label: "Yes", image: "assets/yes.gif" },
  { label: "No", image: "assets/no.gif" }
];


// ========== LEARN PAGE FUNCTIONS ==========

let currentSet = [];
let learnIndex = 0;

function startLearning(type) {
  document.querySelector(".category-buttons").style.display = "none";
  document.getElementById("lessonContainer").style.display = "block";
  currentSet = type === "alphabets" ? alphabets : phrases;
  learnIndex = 0;
  showSign();
}

function showSign() {
  const label = document.getElementById("signLabel");
  const image = document.getElementById("signImage");
  const video = document.getElementById("signVideo");

  if (!label || !image) return;

  const item = currentSet[learnIndex];
  label.textContent = item.label;

  // Show video if .mp4/.webm, else show image
  if (item.image.endsWith(".mp4") || item.image.endsWith(".webm")) {
    video.src = item.image;
    video.style.display = "block";
    image.style.display = "none";
  } else {
    image.src = item.image;
    image.style.display = "block";
    video.style.display = "none";
  }
}

function nextSign() {
  learnIndex = (learnIndex + 1) % currentSet.length;
  showSign();
}

function prevSign() {
  learnIndex = (learnIndex - 1 + currentSet.length) % currentSet.length;
  showSign();
}

function backToMenu() {
  document.getElementById("lessonContainer").style.display = "none";
  document.querySelector(".category-buttons").style.display = "block";
}

// ========== QUIZ PAGE ==========

// Automatically build quiz from alphabets + phrases
let quiz = [];

alphabets.forEach(item => {
  quiz.push({
    question: "What letter does this sign represent?",
    image: item.image,
    options: generateOptions(item.label, alphabets.map(a => a.label)),
    answer: item.label
  });
});

phrases.forEach(item => {
  quiz.push({
    question: "What phrase does this sign represent?",
    image: item.image,
    options: generateOptions(item.label, phrases.map(p => p.label)),
    answer: item.label
  });
});

// Utility: generate 3 random options including correct one
function generateOptions(correct, allOptions) {
  let shuffled = allOptions.sort(() => 0.5 - Math.random());
  let options = shuffled.slice(0, 2); // pick 2 random others
  if (!options.includes(correct)) options.push(correct);
  return options.sort(() => 0.5 - Math.random()); // shuffle again
}

let qIndex = 0;
let score = 0;

function loadQuestion() {
  const q = quiz[qIndex];
  const questionEl = document.getElementById("question");
  const optionsEl = document.getElementById("options");
  const resultEl = document.getElementById("result");

  if (!questionEl) return;

  questionEl.innerHTML = `
    <img src="${q.image}" width="200"><br>
    ${q.question}
  `;
  optionsEl.innerHTML = "";
  resultEl.textContent = "";

  q.options.forEach(opt => {
    const btn = document.createElement("button");
    btn.className = "optBtn";
    btn.textContent = opt;
    btn.onclick = () => checkAnswer(opt);
    optionsEl.appendChild(btn);
  });

  updateProgress();
}

function checkAnswer(selected) {
  const correct = quiz[qIndex].answer;
  const resultEl = document.getElementById("result");

  if (selected === correct) {
    resultEl.textContent = "✅ Correct!";
    score++;
  } else {
    resultEl.textContent = `❌ Wrong! Correct answer: ${correct}`;
  }

  document.querySelectorAll(".optBtn").forEach(btn => (btn.disabled = true));
}

function nextQuestion() {
  qIndex++;
  if (qIndex < quiz.length) {
    loadQuestion();
  } else {
    showFinalScore();
  }
}

function updateProgress() {
  const resultEl = document.getElementById("result");
  if (resultEl)
    resultEl.innerHTML += `<br>Question ${qIndex + 1} of ${quiz.length}`;
}

function showFinalScore() {
  const questionEl = document.getElementById("question");
  const optionsEl = document.getElementById("options");
  const resultEl = document.getElementById("result");

  questionEl.innerHTML = "🎉 Quiz Completed!";
  optionsEl.innerHTML = "";
  resultEl.innerHTML = `Your final score: <b>${score}/${quiz.length}</b>`;
  score = 0;
  qIndex = 0;
}

document.addEventListener("DOMContentLoaded", () => {
  if (document.getElementById("question")) loadQuestion();
  highlightActiveLink();
  setupDarkMode();
});


// ========== NAVBAR ACTIVE LINK ==========
function highlightActiveLink() {
  const links = document.querySelectorAll("nav a");
  const currentPage = location.pathname.split("/").pop();
  links.forEach(link => {
    if (link.getAttribute("href") === currentPage) {
      link.classList.add("active");
    }
  });
}

// ========== DARK MODE ==========
function setupDarkMode() {
  const toggle = document.getElementById("darkToggle");
  if (!toggle) return;

  // Load preference
  if (localStorage.getItem("darkMode") === "true") {
    document.body.classList.add("dark-mode");
    toggle.textContent = "☀️";
  }

  toggle.addEventListener("click", () => {
    document.body.classList.toggle("dark-mode");
    const isDark = document.body.classList.contains("dark-mode");
    toggle.textContent = isDark ? "☀️" : "🌙";
    localStorage.setItem("darkMode", isDark);
  });
}

