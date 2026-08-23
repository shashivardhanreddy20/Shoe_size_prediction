class ShoeFitAI {
    constructor() {
        this.originalImage = null;
        this.scaleFactor = null;
        
        this.uploadArea = document.getElementById('uploadArea');
        this.fileInput = document.getElementById('fileInput');
        this.analysisSection = document.getElementById('analysisSection');
        this.mainCanvas = document.getElementById('mainCanvas');
        this.overlayCanvas = document.getElementById('overlayCanvas');
        this.processBtn = document.getElementById('processBtn');
        this.resetBtn = document.getElementById('resetBtn');
        this.results = document.getElementById('results');
        this.guidance = document.getElementById('guidance');
        
        this.ctx = this.mainCanvas.getContext('2d');
        this.overlayCtx = this.overlayCanvas.getContext('2d');
        
        this.init();
    }
    
    init() {
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        
        this.fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) this.loadImage(e.target.files[0]);
        });
        
        ['dragover', 'dragleave', 'drop'].forEach(event => {
            this.uploadArea.addEventListener(event, (e) => {
                e.preventDefault();
                e.stopPropagation();
                if (event === 'dragover') this.uploadArea.classList.add('dragover');
                if (event === 'dragleave') this.uploadArea.classList.remove('dragover');
                if (event === 'drop' && e.dataTransfer.files.length > 0) {
                    this.uploadArea.classList.remove('dragover');
                    this.loadImage(e.dataTransfer.files[0]);
                }
            });
        });
        
        this.processBtn.addEventListener('click', () => this.analyzeImage());
        this.resetBtn.addEventListener('click', () => this.reset());
    }
    
    loadImage(file) {
        if (!file.type.startsWith('image/')) {
            this.showGuidance('Please upload an image file (JPG, PNG)', 'error');
            return;
        }
        
        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => {
                this.originalImage = img;
                this.displayImage(img);
                this.analysisSection.style.display = 'block';
                this.results.style.display = 'none';
                this.hideGuidance();
                setTimeout(() => this.analysisSection.scrollIntoView({ behavior: 'smooth' }), 100);
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }
    
    displayImage(img) {
        const maxWidth = 800;
        const scale = Math.min(1, maxWidth / img.width);
        
        this.mainCanvas.width = img.width * scale;
        this.mainCanvas.height = img.height * scale;
        this.overlayCanvas.width = this.mainCanvas.width;
        this.overlayCanvas.height = this.mainCanvas.height;
        
        this.ctx.drawImage(img, 0, 0, this.mainCanvas.width, this.mainCanvas.height);
    }
    
    async analyzeImage() {
        if (!isCvReady()) {
            this.showGuidance('OpenCV is still loading. Please wait...', 'warning');
            return;
        }
        
        if (!this.originalImage) {
            this.showGuidance('Please upload an image first', 'error');
            return;
        }
        
        this.processBtn.disabled = true;
        this.processBtn.textContent = 'Analyzing...';
        this.results.style.display = 'none';
        this.hideGuidance();
        this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
        
        try {
            const result = await this.processWithOpenCV();
            this.displayResults(result);
        } catch (error) {
            console.error('Analysis error:', error);
            this.showGuidance('Analysis failed: ' + error.message, 'error');
        } finally {
            this.processBtn.disabled = false;
            this.processBtn.textContent = 'Analyze Foot';
        }
    }
    
    async processWithOpenCV() {
        const src = cv.imread(this.mainCanvas);
        const gray = new cv.Mat();
        const blurred = new cv.Mat();
        const edges = new cv.Mat();
        const closed = new cv.Mat();
        const contours = new cv.MatVector();
        const hierarchy = new cv.Mat();
        
        try {
            cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
            cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0);
            
            cv.Canny(blurred, edges, 20, 60);
            
            const kernel = cv.Mat.ones(7, 7, cv.CV_8U);
            cv.morphologyEx(edges, closed, cv.MORPH_CLOSE, kernel);
            kernel.delete();
            
            cv.findContours(closed, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
            
            console.log('Total contours:', contours.size());
            
            const analysis = this.analyzeContours(contours, src);
            
            let measurement = null;
            if (analysis.a4 && analysis.foot) {
                measurement = this.calculateFootLength(analysis.foot, analysis.a4);
            }
            
            const confidence = this.calculateConfidence(analysis, measurement);
            
            return { ...analysis, confidence, measurement };
            
        } finally {
            src.delete();
            gray.delete();
            blurred.delete();
            edges.delete();
            closed.delete();
            contours.delete();
            hierarchy.delete();
        }
    }
    
    analyzeContours(contours, src) {
        const results = {
            a4: null,
            foot: null,
            allContours: []
        };
        
        const imgArea = src.cols * src.rows;
        const minArea = imgArea * 0.005;
        const maxArea = imgArea * 0.95;
        
        for (let i = 0; i < contours.size(); i++) {
            const contour = contours.get(i);
            const area = cv.contourArea(contour);
            
            if (area < minArea || area > maxArea) continue;
            
            const rect = cv.boundingRect(contour);
            const rotatedRect = cv.minAreaRect(contour);
            const rotW = rotatedRect.size.width;
            const rotH = rotatedRect.size.height;
            const rotatedAspect = Math.max(rotW, rotH) / Math.min(rotW, rotH);
            
            const extent = area / (rect.width * rect.height);
            
            const hull = new cv.Mat();
            cv.convexHull(contour, hull);
            const hullArea = cv.contourArea(hull);
            const solidity = hullArea > 0 ? area / hullArea : 0;
            
            const hullRotatedRect = cv.minAreaRect(hull);
            const hullRotW = hullRotatedRect.size.width;
            const hullRotH = hullRotatedRect.size.height;
            const hullAspect = Math.max(hullRotW, hullRotH) / Math.min(hullRotW, hullRotH);
            const hullExtent = hullArea / (hullRotW * hullRotH);
            
            hull.delete();
            
            const a4AspectScore = Math.max(0, 1.0 - Math.abs(hullAspect - 1.414) / 0.5);
            const a4SolidityScore = solidity > 0.9 ? 1.0 : solidity / 0.9;
            const a4Score = (a4AspectScore * 0.7 + a4SolidityScore * 0.3);
            
            const isA4Candidate = hullAspect > 1.2 && hullAspect < 1.8 && hullExtent > 0.6 && solidity > 0.85;
            
            results.allContours.push({
                id: i,
                contour,
                area,
                rect,
                rotatedRect,
                hullRotatedRect,
                rotatedAspect: hullAspect,
                extent: hullExtent,
                solidity,
                a4Score,
                isA4Candidate,
                centerX: rect.x + rect.width / 2,
                centerY: rect.y + rect.height / 2,
                originalAspect: rotatedAspect
            });
        }
        
        results.allContours.sort((a, b) => b.area - a.area);
        
        const a4Candidates = results.allContours.filter(c => c.isA4Candidate);
        if (a4Candidates.length > 0) {
            results.a4 = a4Candidates.sort((a, b) => b.a4Score - a.a4Score)[0];
            results.a4.bestRect = results.a4.hullRotatedRect;
        } else {
            results.a4 = results.allContours.find(c => c.rotatedAspect > 1.0 && c.rotatedAspect < 2.5);
            if (results.a4) results.a4.bestRect = results.a4.rotatedRect;
        }
        
        if (results.a4) {
            const others = results.allContours.filter(c => c !== results.a4);
            
            const withDistance = others.map(c => {
                const dx = c.centerX - results.a4.centerX;
                const dy = c.centerY - results.a4.centerY;
                return { ...c, distance: Math.sqrt(dx*dx + dy*dy) };
            });
            
            const nearby = withDistance.filter(c => 
                c.distance < 600 && c.area > results.a4.area * 0.03
            );
            
            console.log('Nearby objects:', nearby.length);
            
            if (nearby.length > 0) {
                const scored = nearby.map(c => {
                    let footScore = 0;
                    
                    if (c.originalAspect > 1.8) footScore += 30;
                    if (c.originalAspect > 2.2) footScore += 20;
                    if (c.originalAspect > 2.8) footScore -= 15;
                    
                    if (c.solidity < 0.95) footScore += 20;
                    if (c.solidity < 0.90) footScore += 10;
                    
                    if (c.extent > 0.4 && c.extent < 0.9) footScore += 15;
                    
                    const areaRatio = c.area / results.a4.area;
                    if (areaRatio > 0.1 && areaRatio < 0.6) footScore += 25;
                    
                    if (c.centerY > results.a4.centerY) footScore += 10;
                    
                    return { ...c, footScore };
                });
                
                scored.sort((a, b) => b.footScore - a.footScore);
                results.foot = scored[0];
                results.foot.bestRect = results.foot.rotatedRect;
                results.footCandidates = scored.slice(0, 3);
            }
        }
        
        return results;
    }
    
    calculateConfidence(analysis, measurement) {
        let confidence = 0;
        let factors = [];
        let warnings = [];
        
        if (!analysis.a4 || !analysis.foot) {
            return { 
                score: 0, 
                messages: [!analysis.a4 ? 'A4 paper not detected' : 'Foot not detected'],
                factors: [],
                warnings: ['Detection failed']
            };
        }
        
        const a4Quality = analysis.a4.a4Score;
        const a4Confidence = a4Quality * 25;
        confidence += a4Confidence;
        factors.push(`A4 shape quality: ${a4Confidence.toFixed(1)}%`);
        
        const footQuality = Math.min(1, analysis.foot.footScore / 80);
        const footConfidence = footQuality * 25;
        confidence += footConfidence;
        factors.push(`Foot detection score: ${footConfidence.toFixed(1)}%`);
        
        const a4 = analysis.a4.bestRect;
        const shortSide = Math.min(a4.size.width, a4.size.height);
        const longSide = Math.max(a4.size.width, a4.size.height);
        const expectedLong = shortSide * 1.414;
        const scaleError = Math.abs(longSide - expectedLong) / expectedLong;
        const scaleConfidence = Math.max(0, 1 - scaleError * 20) * 25;
        confidence += scaleConfidence;
        factors.push(`Scale consistency: ${scaleConfidence.toFixed(1)}% (error: ${(scaleError*100).toFixed(1)}%)`);
        
        if (scaleError > 0.05) {
            warnings.push(`A4 scale error: ${(scaleError*100).toFixed(1)}% - check paper flatness`);
        }
        
        if (measurement) {
            const lengthCm = measurement.length / 10;
            const widthCm = measurement.width / 10;
            const aspectRatio = measurement.length / measurement.width;
            
            const isReasonableLength = lengthCm >= 20 && lengthCm <= 35;
            const isReasonableWidth = widthCm >= 7 && widthCm <= 15;
            const isReasonableAspect = aspectRatio >= 2.0 && aspectRatio <= 4.0;
            
            let measurementScore = 0;
            if (isReasonableLength) measurementScore += 10;
            if (isReasonableWidth) measurementScore += 10;
            if (isReasonableAspect) measurementScore += 5;
            
            confidence += measurementScore;
            factors.push(`Measurement validity: ${measurementScore}%`);
            
            if (!isReasonableLength) warnings.push(`Unusual length: ${lengthCm.toFixed(1)}cm`);
            if (!isReasonableAspect) warnings.push(`Unusual foot shape - toes may be curled`);
            
            const shortSideMm = shortSide / measurement.pixelsPerMm;
            const longSideMm = longSide / measurement.pixelsPerMm;
            const shortError = Math.abs(shortSideMm - 210) / 210;
            const longError = Math.abs(longSideMm - 297) / 297;
            
            if (shortError > 0.05 || longError > 0.05) {
                warnings.push(`A4 dimension mismatch - short: ${shortSideMm.toFixed(0)}mm, long: ${longSideMm.toFixed(0)}mm`);
                confidence *= 0.8;
            }
        } else {
            confidence = 0;
            warnings.push('No measurement data');
        }
        
        const finalScore = Math.min(100, Math.round(confidence));
        
        return { 
            score: finalScore, 
            messages: factors,
            warnings: warnings,
            details: {
                a4Quality,
                footQuality,
                scaleError: scaleError || 0
            }
        };
    }
    
    calculateFootLength(foot, a4) {
        const a4Rect = a4.bestRect || a4.rotatedRect;
        const footRect = foot.bestRect || foot.rotatedRect;
        
        const a4LongSide = Math.max(a4Rect.size.width, a4Rect.size.height);
        const a4ShortSide = Math.min(a4Rect.size.width, a4Rect.size.height);
        
        const pixelsPerMmLong = a4LongSide / 297;
        const pixelsPerMmShort = a4ShortSide / 210;
        const pixelsPerMmAvg = (pixelsPerMmLong + pixelsPerMmShort) / 2;
        
        const a4Aspect = a4LongSide / a4ShortSide;
        const isConsistent = Math.abs(a4Aspect - 1.414) < 0.1;
        const pixelsPerMm = isConsistent ? pixelsPerMmAvg : pixelsPerMmLong;
        
        const footLongSide = Math.max(footRect.size.width, footRect.size.height);
        const footShortSide = Math.min(footRect.size.width, footRect.size.height);
        
        let footLengthMm = footLongSide / pixelsPerMm;
        const footWidthMm = footShortSide / pixelsPerMm;
        
        const toeCurlFactor = this.estimateToeCurl(foot);
        const correctedLength = footLengthMm * (1 + toeCurlFactor);
        
        return {
            length: correctedLength,
            width: footWidthMm,
            rawLength: footLengthMm,
            toeCurlCorrection: toeCurlFactor,
            pixelsPerMm: pixelsPerMm,
            a4Reference: a4LongSide,
            a4ShortSide: a4ShortSide,
            scaleConsistency: isConsistent
        };
    }
    
    estimateToeCurl(foot) {
        const aspect = foot.originalAspect || foot.rotatedAspect;
        const solidity = foot.solidity;
        
        let curlFactor = 0;
        
        if (aspect < 2.0) curlFactor += 0.08;
        else if (aspect < 2.2) curlFactor += 0.05;
        
        if (solidity > 0.95 && aspect < 2.3) curlFactor += 0.03;
        
        return Math.min(curlFactor, 0.15);
    }
    
    getRecommendedSize(lengthMm, widthMm = null, gender = 'unisex') {
        const lengthCm = lengthMm / 10;
        const lengthInches = lengthCm / 2.54;
        
        const euSize = Math.round(1.5 * lengthCm + 2);
        
        let ukSize = 3 * lengthInches - 23;
        let indiaSize = ukSize;
        
        let usMenSize = 3 * lengthInches - 22;
        let usWomenSize = 3 * lengthInches - 21;
        
        let sizeCategory = 'Adult';
        if (euSize < 33) sizeCategory = 'Children';
        else if (euSize < 40) sizeCategory = 'Youth/Teen';
        
        usMenSize = Math.max(1, usMenSize);
        usWomenSize = Math.max(1, usWomenSize);
        ukSize = Math.max(0, ukSize);
        indiaSize = Math.max(0, indiaSize);
        
        let widthCategory = 'Unknown';
        let widthLetter = '';
        
        if (widthMm) {
            const widthCm = widthMm / 10;
            
            if (gender === 'women') {
                if (widthCm < 8.0) { widthCategory = 'Narrow'; widthLetter = 'AA'; }
                else if (widthCm < 8.8) { widthCategory = 'Medium'; widthLetter = 'B'; }
                else if (widthCm < 9.6) { widthCategory = 'Wide'; widthLetter = 'D'; }
                else { widthCategory = 'Extra Wide'; widthLetter = 'EE'; }
            } else {
                if (widthCm < 9.0) { widthCategory = 'Narrow'; widthLetter = 'C'; }
                else if (widthCm < 10.0) { widthCategory = 'Medium'; widthLetter = 'D'; }
                else if (widthCm < 11.0) { widthCategory = 'Wide'; widthLetter = 'E'; }
                else { widthCategory = 'Extra Wide'; widthLetter = 'EE'; }
            }
        }
        
        return {
            eu: euSize,
            usMen: Math.round(usMenSize * 2) / 2,
            usWomen: Math.round(usWomenSize * 2) / 2,
            uk: Math.round(ukSize * 2) / 2,
            india: Math.round(indiaSize * 2) / 2,
            width: widthCategory,
            widthLetter: widthLetter,
            category: sizeCategory,
            footLengthCm: lengthCm.toFixed(1),
            footLengthInches: lengthInches.toFixed(2)
        };
    }
    
    drawOverlay(analysis) {
        this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
        
        if (analysis.a4) {
            this.drawRotatedRect(analysis.a4.bestRect || analysis.a4.rotatedRect, '#2196F3', 'A4 Reference');
        }
        
        if (analysis.foot) {
            this.drawRotatedRect(analysis.foot.bestRect || analysis.foot.rotatedRect, '#4CAF50', 'Foot');
            
            const rect = analysis.foot.bestRect || analysis.foot.rotatedRect;
            const angle = rect.angle * Math.PI / 180;
            const cx = rect.center.x;
            const cy = rect.center.y;
            const w = rect.size.width;
            const h = rect.size.height;
            
            const isWidthLonger = w > h;
            const lengthDim = isWidthLonger ? w : h;
            const angleOffset = isWidthLonger ? 0 : Math.PI / 2;
            
            const cos = Math.cos(angle + angleOffset);
            const sin = Math.sin(angle + angleOffset);
            
            const x1 = cx - (lengthDim / 2) * cos;
            const y1 = cy - (lengthDim / 2) * sin;
            const x2 = cx + (lengthDim / 2) * cos;
            const y2 = cy + (lengthDim / 2) * sin;
            
            this.overlayCtx.strokeStyle = '#FF5722';
            this.overlayCtx.lineWidth = 3;
            this.overlayCtx.beginPath();
            this.overlayCtx.moveTo(x1, y1);
            this.overlayCtx.lineTo(x2, y2);
            this.overlayCtx.stroke();
            
            this.overlayCtx.fillStyle = '#FF5722';
            this.overlayCtx.beginPath();
            this.overlayCtx.arc(x1, y1, 5, 0, 2 * Math.PI);
            this.overlayCtx.arc(x2, y2, 5, 0, 2 * Math.PI);
            this.overlayCtx.fill();
            
            if (analysis.measurement && analysis.measurement.toeCurlCorrection > 0) {
                this.overlayCtx.strokeStyle = '#FF9800';
                this.overlayCtx.setLineDash([5, 5]);
                this.overlayCtx.lineWidth = 2;
                
                const correction = analysis.measurement.toeCurlCorrection;
                const correctedDim = lengthDim * (1 + correction);
                const x1c = cx - (correctedDim / 2) * cos;
                const y1c = cy - (correctedDim / 2) * sin;
                const x2c = cx + (correctedDim / 2) * cos;
                const y2c = cy + (correctedDim / 2) * sin;
                
                this.overlayCtx.beginPath();
                this.overlayCtx.moveTo(x1c, y1c);
                this.overlayCtx.lineTo(x2c, y2c);
                this.overlayCtx.stroke();
                this.overlayCtx.setLineDash([]);
            }
        }
    }
    
    drawRotatedRect(rotatedRect, color, label) {
        const vertices = cv.RotatedRect.points(rotatedRect);
        
        this.overlayCtx.strokeStyle = color;
        this.overlayCtx.lineWidth = 3;
        this.overlayCtx.beginPath();
        this.overlayCtx.moveTo(vertices[0].x, vertices[0].y);
        for (let i = 1; i < 4; i++) {
            this.overlayCtx.lineTo(vertices[i].x, vertices[i].y);
        }
        this.overlayCtx.closePath();
        this.overlayCtx.stroke();
        
        this.overlayCtx.fillStyle = color;
        this.overlayCtx.font = 'bold 16px Arial';
        this.overlayCtx.fillText(label, rotatedRect.center.x - 30, rotatedRect.center.y);
    }
    
    displayResults(result) {
        this.drawOverlay(result);
        
        const resultsDiv = document.getElementById('results');
        resultsDiv.style.display = 'block';
        
        let html = '<h3>Measurement Results</h3>';
        
        const conf = result.confidence;
        const confidenceClass = conf.score >= 80 ? 'success' : conf.score >= 50 ? 'warning' : 'error';
        
        html += `<div class="alert alert-${confidenceClass}">
            <strong>Confidence: ${conf.score}%</strong>
            ${conf.warnings.length > 0 ? '<br>⚠️ ' + conf.warnings.join('<br>⚠️ ') : ''}
        </div>`;
        
        if (conf.messages && conf.messages.length > 0) {
            html += `<details style="margin-bottom: 15px; font-size: 0.9em; color: #666;">
                <summary>Confidence breakdown</summary>
                <ul style="margin-top: 5px;">
                    ${conf.messages.map(m => `<li>${m}</li>`).join('')}
                </ul>
            </details>`;
        }
        
        if (result.a4 && result.foot && result.measurement) {
            const m = result.measurement;
            
            const genderSelect = document.getElementById('genderSelect');
            const gender = genderSelect ? genderSelect.value : 'unisex';
            
            const sizes = this.getRecommendedSize(m.length, m.width, gender);
            
            let primaryUsSize, primaryUsLabel, secondaryUsInfo;
            
            if (gender === 'men') {
                primaryUsSize = sizes.usMen;
                primaryUsLabel = 'US Men';
                secondaryUsInfo = `Women: US ${sizes.usWomen}`;
            } else if (gender === 'women') {
                primaryUsSize = sizes.usWomen;
                primaryUsLabel = 'US Women';
                secondaryUsInfo = `Men: US ${sizes.usMen}`;
            } else {
                primaryUsSize = `${sizes.usMen} / ${sizes.usWomen}`;
                primaryUsLabel = 'US (Men/Women)';
                secondaryUsInfo = null;
            }
            
            html += `
                <div class="measurement-grid">
                    <div class="measurement-card">
                        <h4>Foot Length</h4>
                        <div class="value">${m.length.toFixed(1)} mm</div>
                        <div class="subvalue">${(m.length / 10).toFixed(2)} cm</div>
                        ${m.toeCurlCorrection > 0 ? `<div style="font-size: 0.8em; color: #FF9800;">+${(m.toeCurlCorrection*100).toFixed(0)}% curl correction</div>` : ''}
                    </div>
                    <div class="measurement-card">
                        <h4>Foot Width</h4>
                        <div class="value">${m.width.toFixed(1)} mm</div>
                        <div class="subvalue">${sizes.width} ${sizes.widthLetter ? `(${sizes.widthLetter})` : ''}</div>
                    </div>
                </div>
                
                <div class="size-recommendations" style="margin-top: 20px;">
                    <h4>Recommended Shoe Sizes</h4>
                    <div class="size-grid" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 15px; margin-top: 15px;">
                        <div class="size-item" style="background: #f8f9fa; padding: 15px; border-radius: 8px; text-align: center; border: 2px solid #e0e0e0;">
                            <span class="size-label" style="display: block; font-size: 0.9em; color: #666; margin-bottom: 5px;">EU</span>
                            <span class="size-value" style="display: block; font-size: 1.5em; font-weight: bold; color: #333;">${sizes.eu}</span>
                        </div>
                        <div class="size-item" style="background: #e3f2fd; padding: 15px; border-radius: 8px; text-align: center; border: 2px solid #2196F3;">
                            <span class="size-label" style="display: block; font-size: 0.9em; color: #1976D2; margin-bottom: 5px; font-weight: 600;">${primaryUsLabel}</span>
                            <span class="size-value" style="display: block; font-size: 1.5em; font-weight: bold; color: #1565C0;">${primaryUsSize}</span>
                        </div>
                        <div class="size-item" style="background: #f8f9fa; padding: 15px; border-radius: 8px; text-align: center; border: 2px solid #e0e0e0;">
                            <span class="size-label" style="display: block; font-size: 0.9em; color: #666; margin-bottom: 5px;">UK / India</span>
                            <span class="size-value" style="display: block; font-size: 1.5em; font-weight: bold; color: #333;">${sizes.uk}</span>
                        </div>
                    </div>
                    
                    ${secondaryUsInfo ? `
                    <div style="margin-top: 10px; padding: 10px; background: #fff3e0; border-radius: 6px; border-left: 4px solid #FF9800; font-size: 0.9em; color: #E65100;">
                        <strong>Alternative:</strong> ${secondaryUsInfo}
                    </div>
                    ` : ''}
                    
                    ${gender === 'unisex' ? `
                    <div style="margin-top: 10px; font-size: 0.85em; color: #666; font-style: italic;">
                        * Select a specific gender above for more accurate width measurements
                    </div>
                    ` : ''}
                </div>
                
                <div class="technical-details" style="background: #f5f5f5; padding: 15px; border-radius: 8px; margin-top: 20px; font-size: 0.9em;">
                    <h4 style="margin-top: 0; color: #333;">Technical Details</h4>
                    <p style="margin: 5px 0;"><strong>Scale:</strong> ${m.pixelsPerMm.toFixed(2)} pixels/mm</p>
                    <p style="margin: 5px 0;"><strong>A4 detected:</strong> ${(m.a4Reference/m.pixelsPerMm).toFixed(0)} × ${(m.a4ShortSide/m.pixelsPerMm).toFixed(0)} mm 
                        ${m.scaleConsistency ? '✓ Valid' : '⚠️ Check alignment'}</p>
                    <p style="margin: 5px 0;"><strong>Raw length:</strong> ${m.rawLength.toFixed(1)} mm</p>
                    <p style="margin: 5px 0;"><strong>Foot aspect ratio:</strong> ${result.foot.originalAspect?.toFixed(2) || result.foot.rotatedAspect.toFixed(2)}</p>
                    <p style="margin: 5px 0;"><strong>Size category:</strong> ${sizes.category}</p>
                </div>
            `;
        } else {
            html += `<div class="alert alert-error">
                Could not detect ${!result.a4 ? 'A4 paper' : 'foot'}. 
                Please ensure the A4 paper is clearly visible and the foot is placed near it.
            </div>`;
        }
        
        resultsDiv.innerHTML = html;
        resultsDiv.scrollIntoView({ behavior: 'smooth' });
    }
    
    showGuidance(message, type = 'info') {
        this.guidance.textContent = message;
        this.guidance.className = `guidance ${type}`;
        this.guidance.style.display = 'block';
    }
    
    hideGuidance() {
        this.guidance.style.display = 'none';
    }
    
    reset() {
        this.originalImage = null;
        this.fileInput.value = '';
        this.analysisSection.style.display = 'none';
        this.results.style.display = 'none';
        this.hideGuidance();
        this.ctx.clearRect(0, 0, this.mainCanvas.width, this.mainCanvas.height);
        this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.shoeFitAI = new ShoeFitAI();
});

function isCvReady() {
    return typeof cv !== 'undefined' && cv.getBuildInformation;
}