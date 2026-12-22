
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const messagesContainer = document.getElementById("messages");
const chatArea = document.getElementById("chatArea");
const welcome = document.getElementById("welcome");
const modelSelect = document.getElementById("modelSelect");
const thinkingToggle = document.getElementById("thinkingToggle");
const connectionStatus = document.getElementById("connectionStatus");

const monitorToggle = document.getElementById("monitorToggle");
const monitorDashboard = document.getElementById("monitorDashboard");
const monitorClose = document.getElementById("monitorClose");
const monitorCompactText = document.getElementById("monitorCompactText");

let activeController = null;
let conversation = [];
let isGenerating = false;

let thinkingEnabled =
    localStorage.getItem("kay-thinking-enabled") !== "false";

let latestMonitor = null;
let liveOutputEstimate = 0;
let liveThinkingEstimate = 0;
let monitorRefreshTimer = null;


// ---------------- THINKING ----------------

function updateThinkingButton() {
    thinkingToggle.textContent =
        `Thinking: ${thinkingEnabled ? "ON" : "OFF"}`;

    thinkingToggle.classList.toggle("active", thinkingEnabled);
}

thinkingToggle.addEventListener("click", () => {
    thinkingEnabled = !thinkingEnabled;

    localStorage.setItem(
        "kay-thinking-enabled",
        String(thinkingEnabled)
    );

    updateThinkingButton();
});


// ---------------- SEND / STOP ----------------

function updateSendButton(generating) {
    if (generating) {
        sendButton.innerHTML = "■";
        sendButton.title = "Stop generation";
        sendButton.classList.add("stop-mode");
    } else {
        sendButton.innerHTML = "↑";
        sendButton.title = "Send message";
        sendButton.classList.remove("stop-mode");
    }

    sendButton.disabled = false;
}

function stopGeneration() {
    if (activeController && isGenerating) {
        activeController.abort();
    }
}


// ---------------- MARKDOWN RENDERING ----------------

async function copyToClipboard(text, button) {
    try {
        await navigator.clipboard.writeText(text);
        
        const originalText = button.textContent;
        button.textContent = "Copied!";

        setTimeout(() => {
            button.textContent = originalText;
        }, 1500);
        
    } catch (error) {
        console.error("Copy failed:", error);
        button.textContent = "Copy failed";
    }
}
// ---------------- CHAT HELPERS ----------------
function renderAssistantMarkdown(element, markdown) {
    if (!element) return;

    element.dataset.markdown = markdown;

    if (
        typeof marked === "undefined" ||
        typeof DOMPurify === "undefined"
    ) {
        element.textContent = markdown;
        return;
    }

    try {
        const html = marked.parse(markdown, {
            gfm: true,
            breaks: true
        });

        element.innerHTML = DOMPurify.sanitize(html);

        element.querySelectorAll("pre").forEach(pre => {
            const button = document.createElement("button");

            button.className = "code-copy-button";
            button.type = "button";
            button.textContent = "Copy";

            button.addEventListener("click", () => {
                const code = pre.querySelector("code");

                copyToClipboard(
                    code ? code.textContent : pre.textContent,
                    button
                );
            });

            pre.appendChild(button);
        });

    } catch (error) {
        console.error("Markdown rendering error:", error);
        element.textContent = markdown;
    }
}

function scrollToBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
}

function createMessage(role) {
    const wrapper = document.createElement("div");
    wrapper.className = `message ${role}`;

    if (role === "user") {
        const content = document.createElement("div");
        content.className = "message-content";

        wrapper.appendChild(content);
        messagesContainer.appendChild(wrapper);

        return { wrapper, content };
    }

    const label = document.createElement("div");
    label.className = "assistant-label";
    label.textContent = "KAY";

    const thinkingBox = document.createElement("div");
    thinkingBox.className = "thinking-box";

    const thinkingHeader = document.createElement("button");
    thinkingHeader.className = "thinking-header";
    thinkingHeader.textContent = "Thinking process  +";

    const thinkingBody = document.createElement("div");
    thinkingBody.className = "thinking-body";
    thinkingBody.hidden = true;

    thinkingHeader.addEventListener("click", () => {
        thinkingBody.hidden = !thinkingBody.hidden;

        thinkingHeader.textContent =
            thinkingBody.hidden
                ? "Thinking process  +"
                : "Thinking process  −";
    });

    thinkingBox.append(thinkingHeader, thinkingBody);

    const content = document.createElement("div");
    content.className = "message-content";
    content.textContent = "Thinking...";

    let responseStatus = null;
    let responseActions = null; 

    if (role === "assistant") {
        responseStatus = document.createElement("div");
        responseStatus.className = "response-status";
        responseStatus.textContent = "Generating...";

        responseActions = document.createElement("div");
        responseActions.className = "response-actions";
        responseActions.hidden = true;

        const copyButton = document.createElement("button");
        copyButton.className = "response-copy-button";
        copyButton.type = "button";
        copyButton.textContent = "Copy";

        copyButton.addEventListener("click", () => {
            copyToClipboard(
                content.dataset.markdown || "",
                copyButton
            );
        });

        const moreIndicator = document.createElement("span");
        moreIndicator.className = "response-more-indicator";
        moreIndicator.textContent = "···";

        responseActions.append(copyButton, moreIndicator);
    }

    wrapper.append(label, thinkingBox, content);

    if (role === "assistant") {
        wrapper.append(responseStatus, responseActions);
    }
    messagesContainer.appendChild(wrapper);

    return {
        wrapper,
        content,
        thinkingBody,
        thinkingHeader,
        responseStatus,
        responseActions,
        label
    };
}


// ---------------- MODELS ----------------

async function loadModels() {
    try {
        const response = await fetch("/api/models");

        if (!response.ok) {
            throw new Error("Unable to load models");
        }

        const data = await response.json();

        modelSelect.innerHTML = "";

        data.models.forEach(model => {
            const option = document.createElement("option");

            option.value = model.name;
            option.textContent = model.name;

            modelSelect.appendChild(option);
        });

        const kayModel = [...modelSelect.options].find(
            option => option.value === "kay:latest"
        );

        if (kayModel) {
            modelSelect.value = "kay:latest";
        }

    } catch (error) {
        console.error(error);
    }
}


// ---------------- HEALTH ----------------

async function checkHealth() {
    try {
        const response = await fetch("/api/health");
        const data = await response.json();

        connectionStatus.textContent =
            data.ollama === "connected"
                ? "Kay is online"
                : "Ollama disconnected";

    } catch {
        connectionStatus.textContent = "Backend disconnected";
    }
}


// ---------------- MONITOR ----------------

function formatNumber(value) {
    return Number(value || 0).toLocaleString();
}

function setText(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

function updateLiveMonitor() {
    const limit = latestMonitor?.context_limit || 8192;

    const estimatedInput = conversation.reduce((total, message) => {
        return total + Math.ceil(
            String(message.content || "").length / 4
        );
    }, 0);

    const estimatedTotal = estimatedInput + liveOutputEstimate;
    const percentage = Math.min(
        100,
        (estimatedTotal / limit) * 100
    );

    monitorCompactText.textContent =
        `Context: ${percentage.toFixed(1)}%`;

    setText("contextUsage", `${percentage.toFixed(1)}%`);

    setText(
        "contextTokens",
        `${formatNumber(estimatedTotal)} / ${formatNumber(limit)} tokens`
    );

    document.getElementById("contextProgress").style.width =
        `${percentage}%`;

    setText("outputTokens", formatNumber(liveOutputEstimate));
    setText("thinkingTokens", formatNumber(liveThinkingEstimate));
}

function updateMonitorStats(stats) {
    if (!stats) return;

    latestMonitor = {
        ...latestMonitor,
        ...stats
    };

    const limit = latestMonitor.context_limit || 8192;
    const promptTokens = Number(stats.prompt_tokens || 0);

    const percentage = Math.min(
        100,
        (promptTokens / limit) * 100
    );

    monitorCompactText.textContent =
        `Context: ${percentage.toFixed(1)}%`;

    setText("contextUsage", `${percentage.toFixed(1)}%`);

    setText(
        "contextTokens",
        `${formatNumber(promptTokens)} / ${formatNumber(limit)} tokens`
    );

    document.getElementById("contextProgress").style.width =
        `${percentage}%`;

    setText("inputTokens", formatNumber(promptTokens));
    setText("outputTokens", formatNumber(stats.output_tokens));
    setText(
        "thinkingTokens",
        formatNumber(stats.thinking_tokens_estimated)
    );

    const breakdown = stats.breakdown || {};

    setText("systemTokens", formatNumber(breakdown.system));
    setText("historyTokens", formatNumber(breakdown.conversation));
    setText("currentTokens", formatNumber(breakdown.current_prompt));
    setText("toolTokens", formatNumber(breakdown.tool_results));

    const duration = Number(stats.eval_duration || 0);
    const output = Number(stats.output_tokens || 0);

    const speed = duration > 0
        ? (output / duration) * 1_000_000_000
        : 0;

    setText("generationSpeed", `${speed.toFixed(2)} tok/s`);

    setText(
        "generationDuration",
        `${(Number(stats.total_duration || 0) / 1_000_000).toFixed(0)} ms`
    );

    setText(
        "loadDuration",
        `${(Number(stats.load_duration || 0) / 1_000_000).toFixed(0)} ms`
    );

    setText(
        "promptDuration",
        `${(Number(stats.prompt_eval_duration || 0) / 1_000_000).toFixed(0)} ms`
    );

    setText("toolCalls", formatNumber(stats.tool_calls));
    setText(
        "toolResultSize",
        `${formatNumber(stats.tool_result_bytes)} bytes`
    );

    refreshMonitor();
}

async function refreshMonitor() {
    try {
        const response = await fetch("/api/monitor/summary");

        if (!response.ok) return;

        const data = await response.json();
        const totals = data.totals || {};

        latestMonitor = {
            ...latestMonitor,
            context_limit: data.context_limit
        };

        setText(
            "totalGenerations",
            formatNumber(totals.total_generations)
        );

        setText(
            "totalInput",
            formatNumber(totals.total_prompt_tokens)
        );

        setText(
            "totalOutput",
            formatNumber(totals.total_output_tokens)
        );

        setText(
            "totalThinking",
            formatNumber(totals.total_thinking_tokens)
        );

        const historyContainer =
            document.getElementById("monitorHistory");

        historyContainer.innerHTML = "";

        if (!data.recent || data.recent.length === 0) {
            historyContainer.textContent =
                "No saved activity yet.";
            return;
        }

        data.recent.forEach(record => {
            const item = document.createElement("div");
            item.className = "history-item";

            const date = new Date(record.timestamp);

            const info = document.createElement("div");

            const title = document.createElement("strong");
            title.textContent = record.model || "Unknown model";

            const subtitle = document.createElement("small");
            subtitle.textContent =
                `${date.toLocaleString()} · ${record.cancelled ? "Stopped" : "Completed"}`;

            info.append(title, subtitle);

            const stats = document.createElement("span");
            stats.textContent =
                `${formatNumber(record.prompt_tokens)} in / ${formatNumber(record.output_tokens)} out`;

            item.append(info, stats);
            historyContainer.appendChild(item);
        });

    } catch (error) {
        console.error("Monitor refresh error:", error);
    }
}


// ---------------- MONITOR DASHBOARD ----------------

function toggleMonitor(force) {
    const shouldOpen =
        typeof force === "boolean"
            ? force
            : monitorDashboard.hidden;

    monitorDashboard.hidden = !shouldOpen;

    if (shouldOpen) {
        refreshMonitor();
    }
}

monitorToggle.addEventListener("click", () => {
    toggleMonitor();
});

monitorClose.addEventListener("click", () => {
    toggleMonitor(false);
});

document.getElementById("refreshMonitor")
    .addEventListener("click", refreshMonitor);


// ---------------- CHAT GENERATION ----------------

async function sendMessage() {
    if (isGenerating) return;

    const text = messageInput.value.trim();

    if (!text) return;

    isGenerating = true;

    activeController = new AbortController();

    liveOutputEstimate = 0;
    liveThinkingEstimate = 0;

    updateLiveMonitor();
    updateSendButton(true);

    welcome.style.display = "none";

    const userMessage = {
        role: "user",
        content: text
    };

    conversation.push(userMessage);

    const userUI = createMessage("user");
    userUI.content.textContent = text;

    messageInput.value = "";

    const assistantUI = createMessage("assistant");

    let thinkingText = "";
    let answerText = "";
    let receivedData = false;
    let finalStats = null;

    scrollToBottom();

    try {
        const response = await fetch("/api/chat", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            signal: activeController.signal,

            body: JSON.stringify({
                model: modelSelect.value,
                messages: conversation,
                think: thinkingEnabled
            })
        });

        if (!response.ok) {
            const error = await response.text();
            throw new Error(error);
        }

        const selectedAgent = response.headers.get("X-Kay-Agent");

        if (selectedAgent) {
            assistantUI.label.textContent =
                `KAY · ${selectedAgent.toUpperCase()}`;
        }

        if (!response.body) {
            throw new Error("Streaming is not supported.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, {
                stream: true
            });

            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
                if (!line.trim()) continue;

                const chunk = JSON.parse(line);
                const message = chunk.message || {};

                receivedData = true;

                if (typeof message.thinking === "string") {
                    thinkingText += message.thinking;
                }

                if (typeof message.content === "string") {
                    answerText += message.content;
                }

                if (chunk._kay_monitor) {
                    finalStats = chunk._kay_monitor;
                    updateMonitorStats(finalStats);
                }

                const calls = message.tool_calls || [];

                if (calls.length > 0) {
                    setText("toolCalls", calls.length);
                }

                if (thinkingText) {
                    assistantUI.thinkingBody.textContent = thinkingText;

                    assistantUI.thinkingHeader.textContent =
                        "Thinking process  −";

                    liveThinkingEstimate = Math.ceil(
                        thinkingText.length / 4
                    );
                }

                if (answerText) {
                    renderAssistantMarkdown(
                        assistantUI.content,
                        answerText
                    );

                    liveOutputEstimate = Math.ceil(
                        answerText.length / 4
                    );

                } else if (thinkingText) {
                    assistantUI.content.textContent = "Thinking...";
                }

                updateLiveMonitor();
                scrollToBottom();
            }
        }

        buffer += decoder.decode();

        if (buffer.trim()) {
            const chunk = JSON.parse(buffer);
            const message = chunk.message || {};

            thinkingText += message.thinking || "";
            answerText += message.content || "";

            if (chunk._kay_monitor) {
                finalStats = chunk._kay_monitor;
                updateMonitorStats(finalStats);
            }

            assistantUI.thinkingBody.textContent = thinkingText;

            renderAssistantMarkdown(
                assistantUI.content,
                answerText
            );
        }

        if (!receivedData) {
            throw new Error("Kay returned no response.");
        }

        if (!answerText.trim()) {
            assistantUI.content.textContent =
                "Kay finished thinking but did not provide a final answer.";
        }

        conversation.push({
            role: "assistant",
            content: answerText
        });

    } catch (error) {
        if (error.name === "AbortError") {
            assistantUI.content.textContent =
                answerText || "Generation stopped.";

            if (answerText.trim()) {
                conversation.push({
                    role: "assistant",
                    content: answerText
                });
            }

            setText("generationStatus", "Stopped");

        } else {
            console.error(error);

            assistantUI.content.textContent =
                `Something went wrong: ${error.message}`;

            conversation.pop();
        }

    } finally {
        activeController = null;
        isGenerating = false;

        if (assistantUI.responseStatus) {
            assistantUI.responseStatus.textContent =
                answerText.trim() ? "Finished" : "Stopped";
        }

        if (assistantUI.responseActions && answerText.trim()) {
            assistantUI.responseActions.hidden = false;
        }

        updateSendButton(false);

        messageInput.focus();
        scrollToBottom();

        refreshMonitor();
    }
}


// ---------------- EVENTS ----------------

sendButton.addEventListener("click", () => {
    if (isGenerating) {
        stopGeneration();
    } else {
        sendMessage();
    }
});

messageInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});

document.getElementById("newChat").addEventListener("click", () => {
    if (isGenerating) return;

    conversation = [];

    messagesContainer.innerHTML = "";
    welcome.style.display = "block";

    liveOutputEstimate = 0;
    liveThinkingEstimate = 0;

    updateLiveMonitor();
});


// ---------------- INITIALIZATION ----------------

updateThinkingButton();
updateSendButton(false);

loadModels();
checkHealth();
refreshMonitor();

monitorRefreshTimer = setInterval(() => {
    if (!monitorDashboard.hidden) {
        refreshMonitor();
    }
}, 30000);
