const dropArea = document.getElementById("dropArea");
const imageInput = document.getElementById("imageInput");
const browseBtn = document.getElementById("browseBtn");
const uploadForm = document.getElementById("uploadForm");

const previewImage = document.getElementById("previewImage");
const previewPlaceholder = document.getElementById("previewPlaceholder");

const messageBox = document.getElementById("messageBox");
const resultContent = document.getElementById("resultContent");
const chartContainer = document.getElementById("chartContainer");
const explanationContent = document.getElementById("explanationContent");
const disclaimerContent = document.getElementById("disclaimerContent");

const severityCard = document.getElementById("severityCard");
const severityDot = document.getElementById("severityDot");
const severityTitle = document.getElementById("severityTitle");
const urgencyText = document.getElementById("urgencyText");
const actionText = document.getElementById("actionText");

const gradcamImage = document.getElementById("gradcamImage");
const gradcamPlaceholder = document.getElementById("gradcamPlaceholder");

browseBtn.addEventListener("click", () => {
    imageInput.click();
});

dropArea.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", () => {
    showPreview(imageInput.files[0]);
});

dropArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
    dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", (e) => {
    e.preventDefault();
    dropArea.classList.remove("dragover");

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        imageInput.files = files;
        showPreview(files[0]);
    }
});

function showPreview(file) {
    if (!file) return;

    const reader = new FileReader();
    reader.onload = function (e) {
        previewImage.src = e.target.result;
        previewImage.style.display = "block";
        previewPlaceholder.style.display = "none";
    };
    reader.readAsDataURL(file);
}

uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    const file = imageInput.files[0];
    if (!file) {
        messageBox.textContent = "Please select an image first.";
        messageBox.className = "message-box error";
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    messageBox.textContent = "Predicting...";
    messageBox.className = "message-box success";

    resultContent.innerHTML = "Processing image...";
    explanationContent.innerHTML = "Generating explanation...";
    disclaimerContent.innerHTML = "Preparing medical note...";
    chartContainer.innerHTML = `<p class="placeholder-text">Loading scores...</p>`;

    if (severityCard) {
        severityCard.style.display = "none";
    }

    if (gradcamImage) {
        gradcamImage.style.display = "none";
        gradcamImage.src = "";
    }

    if (gradcamPlaceholder) {
        gradcamPlaceholder.style.display = "block";
        gradcamPlaceholder.textContent = "Grad-CAM visualization will appear here.";
    }

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        if (data.preview_url) {
            previewImage.src = data.preview_url;
            previewImage.style.display = "block";
            previewPlaceholder.style.display = "none";
        }

        resultContent.innerHTML = `
            <div class="result-main">${data.prediction}</div>
            <div>${data.prediction_full_name}</div>
            <div class="result-sub">Confidence: ${data.confidence}%</div>
            <div class="confidence-badge">${data.confidence_text} confidence</div>
            <div class="result-description">${data.prediction_description}</div>
        `;

        explanationContent.innerHTML = `<p>${data.explanation}</p>`;
        disclaimerContent.innerHTML = `<p>${data.disclaimer}</p>`;

        renderChart(data.all_predictions);

        if (severityCard && severityTitle && urgencyText && actionText && severityDot) {
            severityCard.style.display = "flex";
            severityTitle.textContent = `Severity: ${data.severity}`;
            urgencyText.textContent = data.urgency;
            actionText.textContent = data.action;

            severityCard.className = "severity-card";
            severityCard.classList.add(`severity-${data.urgency_color}`);

            severityDot.className = "severity-dot";
            severityDot.classList.add(`dot-${data.urgency_color}`);
        }

        if (gradcamImage && gradcamPlaceholder) {
            if (data.gradcam_available && data.gradcam_url) {
                gradcamImage.src = data.gradcam_url;
                gradcamImage.style.display = "block";
                gradcamPlaceholder.style.display = "none";
            } else {
                gradcamImage.style.display = "none";
                gradcamPlaceholder.style.display = "block";
                gradcamPlaceholder.textContent = "Grad-CAM visualization not available.";
            }
        }

        messageBox.textContent = data.borderline
            ? "Prediction completed. Borderline case detected."
            : "Prediction completed successfully.";
        messageBox.className = "message-box success";

    } catch (error) {
        messageBox.textContent = error.message;
        messageBox.className = "message-box error";

        resultContent.innerHTML = `<span class="error">Prediction failed.</span>`;
        explanationContent.innerHTML = `<span class="error">Explanation unavailable.</span>`;
        disclaimerContent.innerHTML = `<span class="error">Medical note unavailable.</span>`;
        chartContainer.innerHTML = `<p class="placeholder-text">No scores available.</p>`;

        if (severityCard) {
            severityCard.style.display = "none";
        }

        if (gradcamImage) {
            gradcamImage.style.display = "none";
            gradcamImage.src = "";
        }

        if (gradcamPlaceholder) {
            gradcamPlaceholder.style.display = "block";
            gradcamPlaceholder.textContent = "No visualization available.";
        }
    }
});

function renderChart(predictions) {
    chartContainer.innerHTML = "";

    predictions.forEach(item => {
        const barItem = document.createElement("div");
        barItem.className = "bar-item";

        barItem.innerHTML = `
            <div class="bar-top">
                <span>${item.label} (${item.full_name})</span>
                <span>${item.confidence}%</span>
            </div>
            <div class="bar-bg">
                <div class="bar-fill" style="width: ${item.confidence}%"></div>
            </div>
        `;

        chartContainer.appendChild(barItem);
    });
}
