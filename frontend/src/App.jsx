import React, { useRef, useState } from 'react';
import { Sprout, Leaf, Upload, Image as ImageIcon, ScanSearch, ShieldCheck, AlertTriangle, LoaderCircle, RotateCcw, CheckCircle2, Camera, Info } from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000';

function guidanceFor(crop, disease) {
  const key = `${crop} ${disease}`.toLowerCase();
  if (key.includes('apple') && key.includes('scab')) return {
    symptoms: ['Olive-green to dark, velvety spots may appear on leaves.', 'Spots can become darker as the infection develops.', 'Severe infection may cause yellowing and early leaf drop.'],
    actions: ['Collect fallen affected leaves where practical and dispose of them safely.', 'Avoid overhead watering; keep foliage as dry as practical.', 'Maintain good airflow with suitable spacing and pruning.', 'Ask a local agricultural extension officer about region-appropriate control.']
  };
  return {
    symptoms: ['Check for spots, discoloration, yellowing, wilting or unusual growth.', 'Compare multiple leaves and observe whether symptoms are spreading.', 'The image prediction alone cannot confirm the cause.'],
    actions: ['Take clear photos of the affected leaf and the whole plant in natural light.', 'Avoid unnecessary overhead watering and keep the growing area clean.', 'Monitor nearby plants for similar symptoms.', 'Confirm with a local agricultural officer before applying pesticides or other treatment.']
  };
}

export default function App() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null), [preview, setPreview] = useState('');
  const [result, setResult] = useState(null), [error, setError] = useState('');
  const [loading, setLoading] = useState(false), [dragging, setDragging] = useState(false);

  function chooseFile(f) {
    setError(''); setResult(null);
    if (!f) return;
    if (!f.type.startsWith('image/')) return setError('Please choose an image file (JPG, PNG or WEBP).');
    if (f.size > 10 * 1024 * 1024) return setError('Image is too large. Choose an image under 10 MB.');
    if (preview) URL.revokeObjectURL(preview);
    setFile(f); setPreview(URL.createObjectURL(f));
  }

  async function analyze() {
    if (!file) return setError('Upload a clear crop-leaf image first.');
    setLoading(true); setError(''); setResult(null);
    try {
      const body = new FormData(); body.append('image', file);
      const response = await fetch(`${API_URL}/api/predict`, { method: 'POST', body });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || `Prediction failed (${response.status}).`);
      setResult(data);
    } catch (e) {
      setError(e.message?.includes('Failed to fetch')
        ? `Cannot reach Flask API at ${API_URL}. Check that your backend is running.`
        : (e.message || 'Unable to analyze this image.'));
    } finally { setLoading(false); }
  }

  function reset() {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null); setPreview(''); setResult(null); setError('');
    if (inputRef.current) inputRef.current.value = '';
  }

  const guidance = result ? guidanceFor(result.crop, result.disease) : null;

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-mark"><Sprout size={23}/></span><span>Plant Doctor <b>AI</b></span></a>
      <div className="top-status"><span className="status-dot"/> AI crop screening</div>
    </header>
    <main>
      <section className="hero">
        <div className="eyebrow"><span/> SMARTER CROP CARE</div>
        <h1>Healthy crops start<br/><em>with early detection.</em></h1>
        <p className="hero-copy">Upload a photo of a crop leaf. Plant Doctor AI screens it for supported diseases and shares practical next steps.</p>
        <div className="hero-points"><span><ShieldCheck size={16}/> AI-assisted screening</span><span><Leaf size={16}/> 38 supported classes</span><span><Camera size={16}/> Image-based analysis</span></div>
      </section>

      <section className="workspace">
        <div className="upload-panel">
          <div className="panel-heading"><div><div className="step-label">STEP 01</div><h2>Upload a leaf image</h2><p>Choose a clear photo of one affected leaf.</p></div><span className="step-icon"><Upload size={20}/></span></div>
          <div className={`dropzone ${dragging ? 'dragging' : ''} ${preview ? 'has-image' : ''}`}
            onDragOver={e => {e.preventDefault();setDragging(true);}}
            onDragLeave={() => setDragging(false)}
            onDrop={e => {e.preventDefault();setDragging(false);chooseFile(e.dataTransfer.files?.[0]);}}
            onClick={() => inputRef.current?.click()} role="button" tabIndex={0}
            onKeyDown={e => {if(e.key === 'Enter' || e.key === ' ') inputRef.current?.click();}}>
            <input ref={inputRef} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={e => chooseFile(e.target.files?.[0])}/>
            {preview ? <div className="preview-wrap"><img src={preview} alt="Selected crop leaf"/><span className="change-photo"><ImageIcon size={15}/> Change image</span></div>
              : <div className="empty-upload"><span className="upload-icon"><Upload size={24}/></span><strong>Drop your leaf photo here</strong><span>or <u>browse files</u></span><small>JPG, PNG or WEBP · Maximum 10 MB</small></div>}
          </div>
          <div className="upload-actions">
            <button className="primary-btn" onClick={analyze} disabled={!file || loading}>{loading ? <><LoaderCircle className="spin" size={18}/> Analyzing image...</> : <><ScanSearch size={18}/> Analyze leaf</>}</button>
            <button className="reset-btn" onClick={reset} disabled={loading}><RotateCcw size={16}/> Reset</button>
          </div>
          {error && <div className="error-message"><AlertTriangle size={17}/>{error}</div>}
          <p className="privacy-note"><ShieldCheck size={14}/> Image is sent to your local Flask API for analysis.</p>
        </div>

        <aside className="side-panel">
          <div className="side-icon"><Leaf size={22}/></div><h3>How it works</h3>
          <ol className="steps">
            <li><span>1</span><div><b>Upload a photo</b><small>Choose a clear, well-lit leaf image.</small></div></li>
            <li><span>2</span><div><b>AI screening</b><small>The trained model checks its 38 classes.</small></div></li>
            <li><span>3</span><div><b>Review next steps</b><small>Read the result and preliminary guidance.</small></div></li>
          </ol>
          <div className="side-tip"><Info size={16}/><p>For better screening, photograph one leaf clearly in natural daylight. Avoid blurry or very dark images.</p></div>
        </aside>
      </section>

      {result && <section className="result-section">
        <div className="result-heading"><div><div className="step-label">ANALYSIS COMPLETE</div><h2>Screening result</h2></div><span className="success-tag"><CheckCircle2 size={15}/> Prediction received</span></div>
        <div className="result-card">
          <div className="result-main">
            <div className="result-kicker">PREDICTED CROP</div><h3>{result.crop}</h3>
            <div className="disease-label">Predicted condition</div><div className="disease-name">{result.disease}</div>
            <div className="confidence-row"><span>Model confidence score</span><b>{Number(result.confidence_percent).toFixed(2)}%</b></div>
            <div className="confidence-track"><span style={{width:`${Math.max(0,Math.min(100,Number(result.confidence_percent)))}%`}}/></div>
            <p className="confidence-caption">This score is uncalibrated and is not the probability that the diagnosis is correct.</p>
          </div>
          <div className="result-photo">{preview && <img src={preview} alt="Analyzed leaf photo"/>}<span><CheckCircle2 size={15}/> Image analyzed</span></div>
        </div>
        <div className="guidance-grid">
          <article className="guidance-card"><div className="guidance-title"><span className="symptom-icon"><ScanSearch size={18}/></span><h3>Symptoms to look for</h3></div><ul>{guidance.symptoms.map((x,i)=><li key={i}>{x}</li>)}</ul></article>
          <article className="guidance-card"><div className="guidance-title"><span className="action-icon"><Sprout size={18}/></span><h3>Preliminary precautions</h3></div><ul>{guidance.actions.map((x,i)=><li key={i}>{x}</li>)}</ul></article>
        </div>
        <div className="warning-box"><AlertTriangle size={19}/><div><b>Important: AI screening is not a confirmed diagnosis.</b><p>Predictions can be incorrect, especially on real-world field photos. Confirm with a qualified local agricultural expert before treatment decisions. Nutrient-deficiency detection is not available in this version.</p></div></div>
      </section>}

      <section className="bottom-note"><div className="bottom-leaf"><Leaf size={19}/></div><div><b>Built to support informed crop care</b><p>Plant Doctor AI is an early-screening aid, not a replacement for agricultural expertise.</p></div></section>
    </main>
    <footer>PLANT DOCTOR AI <span>·</span> CROP HEALTH SCREENING</footer>
  </div>;
}