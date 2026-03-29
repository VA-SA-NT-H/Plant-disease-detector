const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const imagePreview = document.getElementById('image-preview');
const uploadContent = document.querySelector('.upload-content');
const analyzeBtn = document.getElementById('analyze-btn');

const loader = document.getElementById('loader');
const resultsPanel = document.getElementById('results-panel');
const diseaseName = document.getElementById('disease-name');
const confidenceFill = document.getElementById('confidence-fill');
const confidenceText = document.getElementById('confidence-text');
const severityLevel = document.getElementById('severity-level');

let selectedFile = null;

// Drag and drop event listeners
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload a valid image file.');
        return;
    }

    selectedFile = file;
    
    // Preview image
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        imagePreview.hidden = false;
        uploadContent.hidden = true;
        analyzeBtn.disabled = false;
        
        // Reset results 
        resultsPanel.classList.add('hidden');
        confidenceFill.style.width = '0%';
    };
    reader.readAsDataURL(file);
}

analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // Show loading state
    analyzeBtn.disabled = true;
    loader.classList.remove('hidden');
    resultsPanel.classList.add('hidden');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error('Failed to analyze image');
        
        const data = await response.json();
        
        // Update UI with results
        diseaseName.textContent = data.prediction;
        severityLevel.textContent = data.severity;
        
        // Set severity color
        if(data.severity === "Healthy") {
            severityLevel.style.color = "#1ed760";
        } else if (data.severity.includes("Stage 1")) {
            severityLevel.style.color = "#ffeb3b";
        } else {
            severityLevel.style.color = "#ff5722";
        }

        // Hide loader, show results
        loader.classList.add('hidden');
        resultsPanel.classList.remove('hidden');
        
        // Animate confidence bar
        setTimeout(() => {
            confidenceFill.style.width = `${data.confidence.toFixed(1)}%`;
            confidenceText.textContent = `Confidence: ${data.confidence.toFixed(1)}%`;
        }, 100);

    } catch (error) {
        console.error(error);
        alert('An error occurred during analysis. Make sure the backend server is running.');
        loader.classList.add('hidden');
    } finally {
        analyzeBtn.disabled = false;
        // Allows re-analysis of the same photo if they wish, though technically it's identical
        analyzeBtn.textContent = 'Scan Another Leaf 🔍';
    }
});
