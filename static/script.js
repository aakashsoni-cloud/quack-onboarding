const resumeJson = document.querySelector("#resumeJson");
const startButton = document.querySelector("#startButton");
const statusText = document.querySelector("#status");
const chatLog = document.querySelector("#chatLog");
const remainingBadge = document.querySelector("#remainingBadge");
const answerForm = document.querySelector("#answerForm");
const answerInput = document.querySelector("#answerInput");
const sendButton = document.querySelector("#sendButton");
const onboardingData = document.querySelector("#onboardingData");
const suggestedReplies = document.querySelector("#suggestedReplies");
const resumeFile = document.querySelector("#resumeFile");
const candidateSnapshot = document.querySelector("#candidateSnapshot");
const collectedGrid = document.querySelector("#collectedGrid");
const repoList = document.querySelector("#repoList");

let sessionId = null;

const replySuggestions = {
  github_profile: ["I do not have GitHub", "github.com/myusername", "I will share it later"],
  target_role: ["Backend Developer", "Full-stack Developer", "ML Engineer", "Technical Lead"],
  seniority_preference: ["Junior", "Mid-level", "Senior", "Lead"],
  core_strengths: ["Python, APIs, databases", "Frontend and backend", "LLM apps and automation"],
  domain_preference: ["SaaS products", "AI tools", "Fintech", "Open to any domain"],
  project_depth: ["Built APIs end to end", "Owned frontend and backend", "Worked on LLM integrations"],
  job_search_priority: ["Learning and growth", "Better compensation", "Remote work", "Stable long-term role"],
  work_mode_location: ["Remote from India", "Hybrid in Bengaluru", "Open to relocation", "Office-based"],
  availability: ["Immediate", "15 days", "30 days", "60 days"],
  compensation_expectation: ["As per company standards", "8-10 LPA", "12-15 LPA", "Open to discuss"],
};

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
  candidateSnapshot.append(
    renderMetric("Name", candidate.name),
    renderMetric("Latest role", candidate.latest_role),
    renderMetric("Experience", candidate.experience_level === "Fresher" ? "Fresher" : (candidate.experience_years ? `${candidate.experience_years} years` : "Fresher")),
    renderMetric("Skills", candidate.skills),
    renderMetric("Email", candidate.email),
    renderMetric("GitHub", candidate.github_profile)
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

function renderSuggestedReplies(currentField, isComplete) {
  suggestedReplies.innerHTML = "";
  if (isComplete || !currentField) {
    return;
  }

  const suggestions = replySuggestions[currentField] || [];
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
  remainingBadge.textContent = payload.is_complete
    ? "Complete"
    : `${payload.missing_fields.length} signals left`;
  remainingBadge.dataset.state = payload.is_complete ? "complete" : "active";
  answerInput.disabled = payload.is_complete;
  sendButton.disabled = payload.is_complete;
  renderCandidateSections(payload.onboarding_data);
  renderSuggestedReplies(payload.current_field, payload.is_complete);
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

async function startOnboarding({ automatic = false } = {}) {
  setStatus("");
  chatLog.innerHTML = "";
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
    const complete = remainingBadge.dataset.state === "complete";
    sendButton.disabled = complete;
    answerInput.disabled = complete;
    if (!complete) {
      answerInput.focus();
    }
  }
});

resumeJson.addEventListener("input", renderResumePreview);
renderResumePreview();
window.addEventListener("load", () => {
  if (!hasAutoStarted) {
    hasAutoStarted = true;
    addMessage("hr", "Upload a candidate resume PDF from the chat bar. I will parse it automatically, review GitHub if listed, then ask only missing or doubtful job-match questions.");
  }
});
