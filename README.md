# visualizador-3d
herramienta para generar gif y videos de elementos 3d

Aplicación de escritorio en Python (PySide6 + PyVista) que carga modelos 3D y
exporta animaciones como **GIF**, **MP4** o **WebM**.

## Cómo abrir la app

Haz **doble clic en `abrir_app.bat`**.

La primera vez tarda unos minutos porque crea el entorno virtual (`.venv`) e
instala las dependencias. Después, la app se abre directamente (si una
actualización agrega dependencias, se instalan solas al abrirla).

> Requiere tener Python instalado (probado con Python 3.14).

### Alternativa: desde la terminal

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m visualizador3d
```

## Requisitos del proyecto

| Aspecto | Requisito |
| --- | --- |
| Lenguaje | Python |
| Tipo de app | App de escritorio (GUI) con PySide6 + pyvistaqt |
| Motor de render | PyVista (VTK) |
| Entrada | Archivos de modelos 3D: STL, OBJ, PLY, GLB/GLTF y otros (vía trimesh), y STEP (vía cascadio/OpenCASCADE) |
| Animación por fotogramas | Carpeta con varios archivos; la secuencia se estira a la duración del video |
| Rotación 360° | Eje (X/Y/Z), número de vueltas, sentido y elevación configurables |
| Trayectoria de cámara | El usuario captura vistas (keyframes) con el mouse y se interpolan |
| Transformaciones | Escala, traslación y rotación con valores inicial → final |
| Combinación | Todo combinable: cámara (fija/rotación/trayectoria) + fotogramas + transformación |
| Salida | GIF, MP4 y WebM |
| Opciones de exportación | FPS, duración, resolución, color de fondo y del modelo, bordes, bucle del GIF |
| Progreso | Barra de progreso durante la exportación |
| Sin modelos | Mensaje en el visor y botones de exportar y vista previa desactivados |
| Vista previa | Reproducir/pausar en el visor, slider de tiempo y miniatura del fotograma exportado |
| Fondo transparente | Casilla en Apariencia; disponible en GIF y WebM (MP4 no admite transparencia) |
| Varios objetos | Se agregan varios archivos a la misma escena, apoyados en el suelo (Z=0) y uno al lado del otro |
| Piezas | Los objetos con nombre de un archivo (nodos GLB/GLTF, objetos `o` o grupos `g` de OBJ, sólidos de STEP) se pueden mover por separado; árbol archivo → piezas |
| Mover piezas | Con el mouse (flechas = mover, anillos = rotar) y con valores numéricos (posición, rotación, escala) |
| Animación por pieza | Opcional, inicial → final, relativa a la posición colocada (vistas explosionadas) |
| Por objeto o pieza | Color propio, mostrar/ocultar, eliminar, duplicar |
| Suelo | Grilla de referencia solo en el visor (no se exporta) |

## Uso

1. **Escena**:
   - «Agregar archivo…» (`.stl`, `.obj`, `.ply`, `.vtk`, `.vtp`, `.glb`, `.gltf`,
     `.off`, `.step`, `.stp`) suma un objeto a la escena, apoyado en el suelo y al lado de lo que
     ya hay. Puedes agregar tantos como quieras.
   - Si el archivo trae **piezas** (objetos con nombre en GLB/GLTF u OBJ, sólidos en STEP), aparece
     como un grupo con sus piezas debajo. STL, PLY y OFF no tienen piezas con
     nombre: se cargan como un solo objeto.
   - Los STEP se convierten a triángulos al abrirlos (los ensamblajes grandes
     pueden tardar) y se cargan en milímetros. No se usan los colores del archivo.
     Si una pieza del STEP contiene varios sólidos, aparece como un subgrupo y
     cada sólido se puede mover por separado.
   - En la lista, la casilla muestra u oculta cada objeto o pieza; los botones
     «Duplicar», «Eliminar» y «Vaciar escena» actúan sobre la selección.
   - «Abrir carpeta de fotogramas…» **reemplaza la escena** por una secuencia
     (un archivo por fotograma, en orden natural: `frame_2` va antes que
     `frame_10`). La secuencia se reparte en toda la duración del video y no se
     combina con otros objetos.
2. **Objeto seleccionado**:
   - Selecciona una pieza con un **clic en el visor** o en la lista. Para mover
     el archivo completo, selecciona el grupo en la lista.
   - En el visor aparece un recuadro naranja con flechas (arrastrar = mover) y
     anillos (arrastrar = rotar). Al mover un grupo se mueven todas sus piezas;
     al mover una pieza, solo ella.
   - Los mismos valores se pueden escribir en Posición, Rotación y Escala (la
     escala solo se cambia con números).
   - Color propio o «Usar color heredado» (el del grupo o el color por defecto).
   - «Animación propia»: valores inicial → final que **se suman** a la posición
     colocada. Ej.: traslación final (0, 0, 5) sube la pieza 5 unidades durante
     el video (vista explosionada).
3. **Apariencia**: color de fondo, color por defecto de los modelos, bordes de la malla,
   suelo de referencia (solo en el visor) y
   **fondo transparente**. La transparencia solo existe en GIF (cada píxel es
   transparente u opaco, los bordes pueden verse algo dentados) y WebM (bordes
   suaves). Si eliges MP4 con fondo transparente, la app avisa y no exporta.
4. **Cámara**, elige un modo:
   - *Fija*: usa la vista actual del visor.
   - *Rotación 360°*: eje (X/Y/Z), número de vueltas, sentido y elevación.
   - *Trayectoria*: mueve la cámara con el mouse, pulsa «Agregar vista» (mínimo 2)
     y la animación pasa suavemente de una vista a la siguiente.
5. **Transformación de toda la escena** (opcional): escala, traslación y rotación con
   valores inicial → final, interpolados durante la animación.
6. **Vista previa**: «Reproducir» anima el modelo en el visor tal como quedará
   exportado; el slider recorre la animación fotograma a fotograma; la
   miniatura muestra el fotograma con la resolución, los colores y el fondo
   finales (cuadros grises = transparente). «Detener» vuelve a la vista libre.
7. **Exportación**: FPS, duración, resolución y bucle del GIF. Pulsa «Exportar»
   y elige `.gif`, `.mp4` o `.webm`. Durante el render se muestra una barra de progreso
   que permite cancelar.

Mientras no haya un modelo cargado, el visor lo indica y los botones de
exportar y de vista previa quedan desactivados.

Todos los modos se combinan: un movimiento de cámara, la transformación de la
escena y la animación propia de cada pieza (o una secuencia de fotogramas)
pueden ir en el mismo video.

## Estructura

| Archivo | Contenido |
| --- | --- |
| `visualizador3d/animation.py` | Lógica de animación pura: cámaras, interpolación, matrices |
| `visualizador3d/scene.py` | Escena con varios objetos: árbol archivo → piezas, colocación y animación por pieza |
| `visualizador3d/loader.py` | Lectura de modelos, piezas con nombre y secuencias |
| `visualizador3d/exporter.py` | Render fuera de pantalla y escritura de GIF/MP4/WebM |
| `visualizador3d/app.py` | Interfaz gráfica |
| `tests/` | Pruebas (`.venv\Scripts\python -m pytest`) |
