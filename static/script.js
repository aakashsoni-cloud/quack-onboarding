const resumeJson = document.querySelector("#resumeJson");
const startButton = document.querySelector("#startButton");
const statusText = document.querySelector("#status");
const chatLog = document.querySelector("#chatLog");
const answerForm = document.querySelector("#answerForm");
const answerInput = document.querySelector("#answerInput");
const sendButton = document.querySelector("#sendButton");
const onboardingData = document.querySelector("#onboardingData");
const suggestedReplies = document.querySelector("#suggestedReplies");
const resumeFile = document.querySelector("#resumeFile");
const candidateSnapshot = document.querySelector("#candidateSnapshot");
const collectedGrid = document.querySelector("#collectedGrid");
const repoList = document.querySelector("#repoList");
const uploadOverlay = document.querySelector("#uploadOverlay");

let sessionId = null;
let isConversationComplete = false;

const signalLabels = {
  github_profile: "GitHub",
  target_role: "Target role",
  seniority_preference: "Seniority",
  core_strengths: "Core strengths",
  domain_preference: "Domain",
  project_depth: "Project proof",
  job_search_priority: "Priority",
  work_mode_location: "Work mode",
  availability: "Availability",
  compensation_expectation: "Compensation",
};

let hasAutoStarted = false;

function addMessage(role, text) {
  const message = document.createElement("div");
  message.className = `message ${role}`;
  message.textContent = text;
  chatLog.appendChild(message);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function setStatus(text, tone = "error") {
  statusText.textContent = text;
  statusText.dataset.tone = tone;
}

function safeValue(value) {
  if (Array.isArray(value)) {
    return value.join(", ");
  }
  if (value === null || value === undefined || value === "") {
    return "Not available";
  }
  return String(value);
}

function renderMetric(label, value) {
  const item = document.createElement("article");
  item.className = "metric-card";
  item.innerHTML = `<span>${label}</span><strong></strong>`;
  item.querySelector("strong").textContent = safeValue(value);
  return item;
}

function renderCandidateSections(data) {
  const candidate = data?.candidate_profile || {};
  const collected = data?.hr_onboarding_data || {};
  const repos = candidate.public_repositories || [];

  candidateSnapshot.innerHTML = "";
  
  let workHistory = "None found";
  if (candidate.work_experience && Array.isArray(candidate.work_experience) && candidate.work_experience.length > 0) {
    workHistory = candidate.work_experience.map(exp => `${exp.role || "Role"} at ${exp.company || "Company"} (${exp.duration || "Duration"})`).join("\n");
  }

  candidateSnapshot.append(
    renderMetric("Name", candidate.name),
    renderMetric("Latest role", candidate.latest_role),
    renderMetric("Experience", candidate.experience_level === "Fresher" ? "Fresher" : (candidate.experience_years ? `${candidate.experience_years} years` : "Fresher")),
    renderMetric("Level", candidate.experience_category || candidate.experience_level || "Not detected"),
    renderMetric("Work History", workHistory),
    renderMetric("Skills", candidate.skills),
    renderMetric("Email", candidate.email),
    renderMetric("GitHub", candidate.github_profile),
    renderMetric("Analysis", candidate.experience_analysis)
  );

  collectedGrid.innerHTML = "";
  for (const [field, label] of Object.entries(signalLabels)) {
    const signal = document.createElement("article");
    signal.className = collected[field] ? "signal-card filled" : "signal-card";
    signal.innerHTML = `<span></span><p></p>`;
    signal.querySelector("span").textContent = label;
    signal.querySelector("p").textContent = safeValue(collected[field]);
    collectedGrid.appendChild(signal);
  }

  repoList.innerHTML = "";
  if (!repos.length) {
    repoList.innerHTML = `<p class="empty-state">If no GitHub profile is found in the resume, Quack will ask for it during onboarding.</p>`;
  } else {
    for (const repo of repos.slice(0, 6)) {
      const repoItem = document.createElement("article");
      repoItem.className = "repo-card";
      repoItem.innerHTML = `
        <div>
          <strong></strong>
          <p></p>
        </div>
        <span></span>
      `;
      repoItem.querySelector("strong").textContent = repo.name || "Repository";
      repoItem.querySelector("p").textContent = repo.description || "No description available";
      repoItem.querySelector("span").textContent = repo.language || "Code";
      repoList.appendChild(repoItem);
    }
  }

  onboardingData.textContent = JSON.stringify(data || {}, null, 2);
}

function renderSuggestedReplies(suggestions) {
  suggestedReplies.innerHTML = "";
  if (!suggestions || !suggestions.length) {
    return;
  }

  for (const suggestion of suggestions) {
    const chip = document.createElement("button");
    chip.className = "reply-chip";
    chip.type = "button";
    chip.textContent = suggestion;
    chip.addEventListener("click", () => {
      answerInput.value = suggestion;
      answerInput.focus();
    });
    suggestedReplies.appendChild(chip);
  }
}

function setConversationState(payload) {
  isConversationComplete = payload.is_complete;
  answerInput.disabled = payload.is_complete;
  sendButton.disabled = payload.is_complete;
  renderCandidateSections(payload.onboarding_data);
  renderSuggestedReplies(payload.is_complete ? [] : (payload.suggested_replies || []));
  addMessage("hr", payload.message);
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload;
}

function renderResumePreview() {
  if (!resumeJson.value.trim()) {
    renderCandidateSections({ candidate_profile: {}, hr_onboarding_data: {} });
    return;
  }

  try {
    renderCandidateSections({
      candidate_profile: JSON.parse(resumeJson.value),
      hr_onboarding_data: {},
    });
  } catch {
    onboardingData.textContent = "{}";
  }
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      resolve(result.includes(",") ? result.split(",")[1] : result);
    };
    reader.onerror = () => reject(new Error("Could not read resume PDF."));
    reader.readAsDataURL(file);
  });
}

function hideUploadOverlay() {
  if (uploadOverlay) {
    uploadOverlay.style.display = "none";
  }
  answerForm.style.display = "";
}

async function startOnboarding({ automatic = false } = {}) {
  setStatus("");
  hideUploadOverlay();
  chatLog.querySelectorAll(".message").forEach(m => m.remove());
  sessionId = null;
  suggestedReplies.innerHTML = "";

  let parsedResume;
  try {
    parsedResume = JSON.parse(resumeJson.value);
  } catch {
    setStatus("Resume JSON is not valid.");
    return;
  }

  try {
    startButton.disabled = true;
    startButton.textContent = automatic ? "Starting..." : "Restarting...";
    const payload = await postJson("/api/start", { resume_data: parsedResume });
    sessionId = payload.session_id;
    addMessage("hr", "I reviewed the available candidate data. I will now collect the missing job-match signals one at a time.");
    setConversationState(payload);
    answerInput.focus();
  } catch (error) {
    setStatus(error.message);
    addMessage("hr", "I could not start onboarding yet. Check the source data and try again.");
  } finally {
    startButton.disabled = false;
    startButton.textContent = "Restart onboarding";
  }
}

resumeFile.addEventListener("change", async () => {
  setStatus("");
  const file = resumeFile.files?.[0];
  if (!file) {
    return;
  }
  if (file.type && file.type !== "application/pdf") {
    setStatus("Only PDF resumes are supported.");
    return;
  }

  try {
    resumeFile.disabled = true;
    hideUploadOverlay();
    addMessage("hr", "Reading the resume PDF now. I will extract the candidate profile and start onboarding automatically.");
    const fileBase64 = await fileToBase64(file);
    const payload = await postJson("/api/resume/parse", {
      filename: file.name,
      file_base64: fileBase64,
    });
    resumeJson.value = JSON.stringify(payload.resume_data, null, 2);
    renderResumePreview();
    setStatus("Resume parsed. Quack is starting onboarding.", "success");
    await startOnboarding({ automatic: true });
  } catch (error) {
    setStatus(error.message);
    addMessage("hr", "I could not parse that PDF. Try another text-based resume PDF.");
  } finally {
    resumeFile.disabled = false;
    resumeFile.value = "";
  }
});

startButton.addEventListener("click", async () => {
  startOnboarding();
});

answerForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setStatus("");

  const answer = answerInput.value.trim();
  if (!sessionId || !answer) {
    return;
  }

  addMessage("candidate", answer);
  answerInput.value = "";

  try {
    sendButton.disabled = true;
    const payload = await postJson("/api/message", { session_id: sessionId, answer });
    setConversationState(payload);
  } catch (error) {
    setStatus(error.message);
  } finally {
    sendButton.disabled = isConversationComplete;
    answerInput.disabled = isConversationComplete;
    if (!isConversationComplete) {
      answerInput.focus();
    }
  }
});

resumeJson.addEventListener("input", renderResumePreview);
renderResumePreview();
window.addEventListener("load", () => {
  if (!hasAutoStarted) {
    hasAutoStarted = true;
  }
});
