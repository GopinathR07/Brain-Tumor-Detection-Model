// Aura PACS Dashboard App Logic

document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('file-input');
    const selectedFileContainer = document.getElementById('selected-file-container');
    const selectedFileName = document.getElementById('selected-file-name');
    const selectedFileSize = document.getElementById('selected-file-size');
    const btnRemoveFile = document.getElementById('btn-remove-file');
    const btnAnalyze = document.getElementById('btn-analyze');
    
    // Metadata fields
    const metaPatientId = document.getElementById('meta-patient-id');
    const metaDate = document.getElementById('meta-date');
    
    // Workspace panels
    const pacsPlaceholder = document.getElementById('pacs-placeholder');
    const compareView = document.getElementById('compare-view');
    const blendView = document.getElementById('blend-view');
    
    // Viewport images
    const imgCompareOriginal = document.getElementById('img-compare-original');
    const imgCompareGradcam = document.getElementById('img-compare-gradcam');
    
    // Canvas blending
    const blendCanvas = document.getElementById('blend-canvas');
    const blendRange = document.getElementById('blend-range');
    const blendVal = document.getElementById('blend-val');
    const ctx = blendCanvas.getContext('2d');
    
    // Tabs
    const tabCompare = document.getElementById('tab-compare');
    const tabBlend = document.getElementById('tab-blend');
    
    // Results panels
    const resultsSection = document.getElementById('results-section');
    const outcomeAlert = document.getElementById('outcome-alert');
    const outcomeIcon = document.getElementById('outcome-icon');
    const outcomeStatusTitle = document.getElementById('outcome-status-title');
    const outcomeStatusDesc = document.getElementById('outcome-status-desc');
    const resultTumorType = document.getElementById('result-tumor-type');
    const clinicalNotes = document.getElementById('clinical-notes');
    const progressRing = document.getElementById('progress-ring');
    const confidencePercentage = document.getElementById('confidence-percentage');
    
    // Notes & Actions
    const notesSection = document.getElementById('notes-section');
    const radiologistNotes = document.getElementById('radiologist-notes');
    const btnResetReport = document.getElementById('btn-reset-report');
    const btnPrint = document.getElementById('btn-print');
    
    // Verification Metrics
    const metricTestAcc = document.getElementById('metric-test-acc');
    const metricSensSpec = document.getElementById('metric-sens-spec');
    const metricF1Prec = document.getElementById('metric-f1-prec');
    
    // Lightbox modal
    const chartCurves = document.getElementById('chart-curves');
    const chartMatrix = document.getElementById('chart-matrix');
    const chartLightbox = document.getElementById('chart-lightbox');
    const lightboxImg = document.getElementById('lightbox-img');
    const lightboxCaption = document.getElementById('lightbox-caption');
    const lightboxClose = document.getElementById('lightbox-close');
    
    // Print fields
    const printReportWrapper = document.getElementById('print-report-wrapper');
    const printReportId = document.getElementById('print-report-id');
    const printPatientId = document.getElementById('print-patient-id');
    const printAcqDate = document.getElementById('print-acq-date');
    const printImgOrig = document.getElementById('print-img-orig');
    const printImgCam = document.getElementById('print-img-cam');
    const printOutcomeClass = document.getElementById('print-outcome-class');
    const printTumorDetails = document.getElementById('print-tumor-details');
    const printNotesClinical = document.getElementById('print-notes-clinical');
    const printNotesRadiologist = document.getElementById('print-notes-radiologist');
    
    // State variables
    let selectedFile = null;
    let originalImageBase64 = null;
    let gradcamImageBase64 = null;
    let imgOrig = new Image();
    let imgGrad = new Image();
    let imagesLoaded = 0;
    
    // -------------------------------------------------------------
    // Initialization & Server Check
    // -------------------------------------------------------------
    
    // Set static date and random Patient ID on startup
    const todayStr = new Date().toISOString().split('T')[0];
    metaDate.textContent = todayStr;
    
    async function checkServerHealth() {
        try {
            const res = await fetch('/health');
            const data = await res.json();
            if (data.status === 'healthy') {
                document.getElementById('model-status-type').textContent = data.model_loaded ? 'ResNet-18 Checkpoint' : 'ResNet-18 (Untrained)';
                document.getElementById('device-status-type').textContent = data.device.toUpperCase();
            }
        } catch (e) {
            console.error('Failed to contact server health endpoint:', e);
            document.querySelector('.status-indicator span:last-child').textContent = 'Server Offline';
            document.querySelector('.dot').style.backgroundColor = 'var(--color-danger)';
            document.querySelector('.dot').style.boxShadow = '0 0 8px var(--color-danger)';
        }
    }
    
    checkServerHealth();
    
    // Fetch metrics file if exists, to display actual validation values
    async function loadTestMetrics() {
        try {
            const res = await fetch('/artifacts/evaluation_summary.txt');
            if (res.ok) {
                const text = await res.text();
                // Parse metrics out of evaluation summary
                const accMatch = text.match(/Test Accuracy:\s*([\d.]+%)/);
                const precMatch = text.match(/Precision\s*\(Positive Predictive Value\):\s*([\d.]+%)/);
                const recallMatch = text.match(/Recall\s*\(Sensitivity \/ True Positive Rate\):\s*([\d.]+%)/);
                const specMatch = text.match(/Specificity\s*\(True Negative Rate\):\s*([\d.]+%)/);
                const f1Match = text.match(/F1-score:\s*([\d.]+%)/);
                
                if (accMatch) metricTestAcc.textContent = accMatch[1];
                if (recallMatch && specMatch) metricSensSpec.textContent = `${recallMatch[1]} / ${specMatch[1]}`;
                if (f1Match && precMatch) metricF1Prec.textContent = `${f1Match[1]} / ${precMatch[1]}`;
            }
        } catch (e) {
            console.warn("Couldn't read evaluation summary file, using defaults.", e);
        }
    }
    
    loadTestMetrics();

    // -------------------------------------------------------------
    // Drag & Drop Upload Handlers
    // -------------------------------------------------------------
    
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        }, false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
        }, false);
    });
    
    uploadZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length) {
            handleFileSelection(files[0]);
        }
    });
    
    uploadZone.addEventListener('click', () => {
        fileInput.click();
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFileSelection(e.target.files[0]);
        }
    });
    
    function generatePatientMetadata() {
        const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        const randomLetters = letters[Math.floor(Math.random() * 26)] + letters[Math.floor(Math.random() * 26)];
        const randomNum = Math.floor(100 + Math.random() * 900);
        const patientId = `MR-${randomNum}-${randomLetters}`;
        
        metaPatientId.textContent = patientId;
        printPatientId.textContent = patientId;
        
        const reportId = `AURA-${todayStr.replace(/-/g, '')}-${Math.floor(1000 + Math.random() * 9000)}`;
        printReportId.textContent = `Report ID: ${reportId}`;
    }
    
    function handleFileSelection(file) {
        if (!file.type.startsWith('image/')) {
            alert('Invalid file format. Please upload an image file (MRI Scan).');
            return;
        }
        selectedFile = file;
        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = formatBytes(file.size);
        
        selectedFileContainer.style.display = 'flex';
        uploadZone.style.display = 'none';
        btnAnalyze.disabled = false;
        
        generatePatientMetadata();
        resetOutputs();
    }
    
    btnRemoveFile.addEventListener('click', (e) => {
        e.stopPropagation();
        selectedFile = null;
        fileInput.value = '';
        selectedFileContainer.style.display = 'none';
        uploadZone.style.display = 'flex';
        btnAnalyze.disabled = true;
        resetOutputs();
    });
    
    function formatBytes(bytes, decimals = 2) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    }
    
    // -------------------------------------------------------------
    // Inference Execution
    // -------------------------------------------------------------
    
    btnAnalyze.addEventListener('click', async () => {
        if (!selectedFile) return;
        
        // Show loading state
        btnAnalyze.disabled = true;
        const btnText = btnAnalyze.querySelector('span');
        const btnIcon = btnAnalyze.querySelector('i');
        
        btnText.textContent = 'Analyzing Scan...';
        btnIcon.className = 'spinner';
        
        const formData = new FormData();
        formData.append('file', selectedFile);
        
        try {
            const res = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            
            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.detail || 'Inference failed');
            }
            
            const data = await res.json();
            displayResults(data);
            
        } catch (e) {
            alert(`Error: ${e.message}`);
            btnAnalyze.disabled = false;
            btnText.textContent = 'Execute Inference';
            btnIcon.className = 'fa-solid fa-circle-play';
        }
    });
    
    function resetOutputs() {
        pacsPlaceholder.style.display = 'flex';
        compareView.style.display = 'none';
        blendView.style.display = 'none';
        
        resultsSection.style.opacity = '0.3';
        resultsSection.style.pointerEvents = 'none';
        notesSection.style.opacity = '0.3';
        notesSection.style.pointerEvents = 'none';
        
        radiologistNotes.value = '';
        originalImageBase64 = null;
        gradcamImageBase64 = null;
        imagesLoaded = 0;
        
        // Reset confidence ring
        setConfidence(0);
    }
    
    function displayResults(data) {
        // Stop loading state on button
        btnAnalyze.disabled = false;
        const btnText = btnAnalyze.querySelector('span');
        const btnIcon = btnAnalyze.querySelector('i');
        btnText.textContent = 'Execute Inference';
        btnIcon.className = 'fa-solid fa-circle-play';
        
        // Save images
        originalImageBase64 = data.original_image;
        gradcamImageBase64 = data.gradcam_image;
        
        // Setup Compare Viewports
        imgCompareOriginal.src = originalImageBase64;
        imgCompareGradcam.src = gradcamImageBase64;
        
        // Load images into memory for Canvas Blending
        imagesLoaded = 0;
        imgOrig = new Image();
        imgGrad = new Image();
        
        imgOrig.onload = checkImagesLoaded;
        imgGrad.onload = checkImagesLoaded;
        
        imgOrig.src = originalImageBase64;
        imgGrad.src = gradcamImageBase64;
        
        // Hide placeholder and display comparative view by default
        pacsPlaceholder.style.display = 'none';
        showViewTab('compare');
        
        // Populate results fields
        resultsSection.style.opacity = '1';
        resultsSection.style.pointerEvents = 'auto';
        notesSection.style.opacity = '1';
        notesSection.style.pointerEvents = 'auto';
        
        // Outcome Alert Styling
        if (data.tumor) {
            outcomeAlert.className = 'outcome-alert positive';
            outcomeIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
            outcomeStatusTitle.textContent = 'Tumor Detected';
            outcomeStatusDesc.textContent = 'AI model indicates focal tissue abnormalities matching lesion characteristics.';
            resultTumorType.textContent = data.tumor_type;
            resultTumorType.parentElement.style.display = 'block';
            
            // Print report styling
            printOutcomeClass.className = 'print-outcome positive';
            printOutcomeClass.textContent = `TUMOR DETECTED (CONFIDENCE: ${(data.confidence * 100).toFixed(1)}%)`;
            printTumorDetails.innerHTML = `<strong>Classification:</strong> ${data.tumor_type}`;
            printNotesClinical.innerHTML = `Model indicates diagnostic significance at localized cerebral regions. Clinical notes: ${data.clinical_notes}`;
        } else {
            outcomeAlert.className = 'outcome-alert negative';
            outcomeIcon.innerHTML = '<i class="fa-solid fa-circle-check"></i>';
            outcomeStatusTitle.textContent = 'No Pathology Detected';
            outcomeStatusDesc.textContent = 'No significant features indicating brain tumors were localized by the AI network.';
            resultTumorType.textContent = 'None';
            resultTumorType.parentElement.style.display = 'none';
            
            // Print report styling
            printOutcomeClass.className = 'print-outcome negative';
            printOutcomeClass.textContent = `NO PATHOLOGY DETECTED (CONFIDENCE: ${(data.confidence * 100).toFixed(1)}%)`;
            printTumorDetails.innerHTML = `<strong>Classification:</strong> Unremarkable Brain MRI`;
            printNotesClinical.innerHTML = `Normal structural MRI scan within AI training parameters. ${data.clinical_notes}`;
        }
        
        clinicalNotes.textContent = data.clinical_notes;
        
        // Set confidence meter
        setConfidence(data.confidence * 100);
        
        // Fill print data
        printAcqDate.textContent = metaDate.textContent;
        printImgOrig.src = originalImageBase64;
        printImgCam.src = gradcamImageBase64;
    }
    
    // Circular confidence meter loader
    function setConfidence(percent) {
        confidencePercentage.textContent = `${Math.round(percent)}%`;
        
        const radius = progressRing.r.baseVal.value;
        const circumference = 2 * Math.PI * radius;
        
        progressRing.style.strokeDasharray = `${circumference} ${circumference}`;
        
        const offset = circumference - (percent / 100) * circumference;
        progressRing.style.strokeDashoffset = offset;
    }
    
    // -------------------------------------------------------------
    // Canvas Blending Renderer
    // -------------------------------------------------------------
    
    function checkImagesLoaded() {
        imagesLoaded++;
        if (imagesLoaded === 2) {
            renderBlend();
        }
    }
    
    function renderBlend() {
        if (imagesLoaded < 2) return;
        
        const width = imgOrig.naturalWidth || 512;
        const height = imgOrig.naturalHeight || 512;
        
        blendCanvas.width = width;
        blendCanvas.height = height;
        
        ctx.clearRect(0, 0, width, height);
        
        // Draw base original scan
        ctx.drawImage(imgOrig, 0, 0, width, height);
        
        // Overlay Grad-CAM image with transparency
        const opacity = blendRange.value / 100;
        ctx.globalAlpha = opacity;
        ctx.drawImage(imgGrad, 0, 0, width, height);
        
        // Restore global alpha
        ctx.globalAlpha = 1.0;
    }
    
    blendRange.addEventListener('input', (e) => {
        const val = e.target.value;
        blendVal.textContent = `${val}%`;
        renderBlend();
    });
    
    // -------------------------------------------------------------
    // Tab Toggling
    // -------------------------------------------------------------
    
    function showViewTab(tab) {
        if (tab === 'compare') {
            tabCompare.classList.add('active');
            tabBlend.classList.remove('active');
            compareView.style.display = 'grid';
            blendView.style.display = 'none';
        } else if (tab === 'blend') {
            tabCompare.classList.remove('active');
            tabBlend.classList.add('active');
            compareView.style.display = 'none';
            blendView.style.display = 'flex';
            // Trigger canvas redraw to ensure size is computed correctly
            renderBlend();
        }
    }
    
    tabCompare.addEventListener('click', () => {
        if (originalImageBase64) showViewTab('compare');
    });
    
    tabBlend.addEventListener('click', () => {
        if (originalImageBase64) showViewTab('blend');
    });
    
    // -------------------------------------------------------------
    // Report Actions & Reset
    // -------------------------------------------------------------
    
    btnResetReport.addEventListener('click', () => {
        if (confirm('Are you sure you want to clear the current session and patient data?')) {
            btnRemoveFile.click();
        }
    });
    
    btnPrint.addEventListener('click', () => {
        if (!originalImageBase64) return;
        
        // Copy Radiologist Notes to the printable container
        const notesText = radiologistNotes.value.trim();
        printNotesRadiologist.textContent = notesText ? notesText : 'No additional clinical observations appended by reviewing radiologist.';
        
        // Print the document
        window.print();
    });
    
    // -------------------------------------------------------------
    // Lightbox Handler for Validation Plots
    // -------------------------------------------------------------
    
    function openLightbox(imgSrc, captionText) {
        lightboxImg.src = imgSrc;
        lightboxCaption.textContent = captionText;
        chartLightbox.style.display = 'flex';
    }
    
    function closeLightbox() {
        chartLightbox.style.display = 'none';
    }
    
    chartCurves.addEventListener('click', () => {
        openLightbox('artifacts/learning_curves.png', 'Model Training Curves (Loss & Accuracy over Epochs)');
    });
    
    chartMatrix.addEventListener('click', () => {
        openLightbox('artifacts/confusion_matrix.png', 'Model Confusion Matrix (Validation Set Evaluation)');
    });
    
    lightboxClose.addEventListener('click', closeLightbox);
    
    chartLightbox.addEventListener('click', (e) => {
        if (e.target === chartLightbox) {
            closeLightbox();
        }
    });
});
