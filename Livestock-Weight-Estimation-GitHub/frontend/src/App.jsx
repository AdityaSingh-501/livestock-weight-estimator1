import React, {useState} from 'react'

export default function App(){
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  async function handleUpload(){
    if(!file) return
    setLoading(true)
    const fd = new FormData()
    fd.append('image', file)
    const res = await fetch('http://localhost:8000/predict', {method:'POST', body: fd})
    const json = await res.json()
    setResult(json)
    setLoading(false)
  }

  return (
    <div style={{maxWidth:800, margin:'2rem auto', fontFamily:'sans-serif'}}>
      <h1>Livestock Weight Estimator (Demo)</h1>
      <input type="file" accept="image/*" onChange={e=>setFile(e.target.files[0])} />
      <div style={{marginTop:12}}>
        <button onClick={handleUpload} disabled={!file || loading}>{loading? 'Predicting...':'Upload & Predict'}</button>
      </div>
      {result && (
        <div style={{marginTop:20}}>
          <h3>Prediction</h3>
          <pre>{JSON.stringify(result, null, 2)}</pre>
        </div>
      )}
    </div>
  )
}
