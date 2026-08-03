// talks straight to the FastAPI backend, no build step / framework needed.
const API_BASE = "http://localhost:8000"; // change this once actually deployed

let accessToken = null;
let currentProjectId = null;
const $ = (sel) => document.querySelector(sel);

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (accessToken) headers["Authorization"] = `Bearer ${accessToken}`;
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!resp.ok) throw new Error(`${resp.status}: ${await resp.text()}`);
  return resp.json();
}

$("#login-btn").addEventListener("click", async () => {
  const email = $("#email").value;
  const password = $("#password").value;
  try {
    const data = await api("/auth/login", { method: "POST", body: JSON.stringify({ email, password }) });
    accessToken = data.access_token;
    $("#auth-status").textContent = `logged in as ${email}`;
    loadProjects();
  } catch (err) {
    $("#auth-status").textContent = `login failed: ${err.message}`;
  }
});

$("#create-project-btn").addEventListener("click", async () => {
  const topic = $("#topic").value.trim();
  const description = $("#description").value.trim();
  if (!topic) return;
  const params = new URLSearchParams({ topic, ...(description ? { description } : {}) });
  await api(`/projects?${params.toString()}`, { method: "POST" });
  $("#topic").value = "";
  $("#description").value = "";
  loadProjects();
});

async function loadProjects() {
  const list = $("#project-list");
  try {
    const projects = await api("/projects");
    if (!projects.length) {
      list.innerHTML = "<p>No projects yet - create one above.</p>";
      return;
    }
    list.innerHTML = "";
    projects.forEach((project) => {
      const item = document.createElement("div");
      item.className = "project-item";
      item.textContent = `${project.topic} - ${project.status}`;
      item.addEventListener("click", () => selectProject(project));
      list.appendChild(item);
    });
  } catch (err) {
    list.innerHTML = `<p>Failed to load projects: ${err.message}</p>`;
  }
}

function selectProject(project) {
  currentProjectId = project.id;
  $("#project-detail").classList.remove("hidden");
  $("#project-detail-title").textContent = project.topic;
  $("#project-detail-output").textContent = JSON.stringify(project, null, 2);
}

document.querySelectorAll(".pipeline button").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!currentProjectId) return;
    const step = btn.dataset.step;
    $("#project-detail-output").textContent = "Running...";
    try {
      const data = await api(`/projects/${currentProjectId}/${step}`, { method: "POST" });
      $("#project-detail-output").textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      $("#project-detail-output").textContent = `Error: ${err.message}`;
    }
  });
});
