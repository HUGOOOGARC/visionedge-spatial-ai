# 👁️ VisionEdge Spatial AI · Analítica de Vídeo y Seguridad Perimetral

Plataforma SaaS de **Visión Artificial en tiempo real** diseñada para transformar flujos de videovigilancia en telemetría de negocio y seguridad perimetral mediante **YOLOv8**, seguimiento multi-objeto **ByteTrack**, álgebra vectorial y mapas de calor gaussianos.

---

## 🧠 Arquitectura del Motor Espacial

```text
[Stream Vídeo (.mp4 / Webcam / Simulador CCTV)]
                      │
                      ▼
1. Inferencia Neuronal (Ultralytics YOLOv8n · PyTorch CPU)
   └── Detección de personas y extracción de coordenadas de anclaje en suelo
                      │
                      ▼
2. Tracking Multi-Objeto (ByteTrack)
   └── Asignación de IDs únicos persistentes y reconstrucción de trayectorias
                      │
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
3. Línea Virtual  4. Polígono ROI  5. Mapa de Calor
   (Producto Cruz)   (Dwell Time)     (Acumulación JET)
```

---

## ✨ Capacidades Comerciales y Técnicas

* **Conteo Bidireccional Vectorial:** Calcula el producto cruzado 2D respecto a una línea configurable para distinguir entradas y salidas sin duplicidades.
* **Control de Zona Restringida (ROI) y Detección de Merodeo:** Mide el tiempo exacto de permanencia (*Dwell Time*) de cada sujeto dentro de un área crítica y dispara alertas cuando se supera el umbral SLA.
* **Mapas de Calor Térmicos (Heatmaps):** Superposición gaussiana en tiempo real sobre el plano de cámara para identificar zonas de alta densidad de tránsito.
* **Integración Empresarial (CSV / JSON Webhook):** Exportación estructurada de KPIs y eventos forenses lista para conectar con sistemas externos.

---

## 🛠️ Stack Tecnológico

* **Visión Artificial & Deep Learning:** Ultralytics YOLOv8, ByteTrack, OpenCV, PyTorch (CPU)
* **Analítica y Visualización:** NumPy, Pandas, Plotly
* **Interfaz y Despliegue:** Streamlit Community Cloud
