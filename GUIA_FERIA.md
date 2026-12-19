# EcoSort Feria: guía de instalación y operación en Windows

EcoSort Feria tiene dos páginas independientes:

- **Celular:** `app_movil.py`, puerto 8501. La persona elige un apodo, fotografía un residuo, revisa la sugerencia y confirma el depósito.
- **Pantalla grande:** `ranking.py`, puerto 8502. Presenta el ranking, las estadísticas y el QR; se actualiza cada tres segundos.
- La página móvil aplica segmentación a la fotografía capturada y muestra lado a lado la imagen original y la imagen anotada, con etiquetas/confianzas para los candidatos. `st.camera_input` captura una foto; no es una transmisión continua de video.

La participación se registra al pulsar **Confirmar**. No hay un sensor que verifique el depósito. El peso y las emisiones evitadas que aparecen en la pantalla son **estimaciones orientativas**, no mediciones del evento. Las fotos no se guardan por defecto; no actives `ECOSORT_GUARDAR_FOTOS` en un equipo compartido sin valorar la privacidad de las personas.

## Por qué hace falta un túnel HTTPS

Los navegadores de los celulares permiten que una página use la cámara cuando se abre con una conexión segura `https://`. La dirección local del portátil, por ejemplo `http://192.168.1.20:8501`, normalmente no es segura para el navegador y bloqueará la cámara.

Cloudflare Tunnel crea una dirección pública HTTPS y la conecta temporalmente con la página móvil que corre en el portátil. El túnel no mueve la app a la nube: el portátil sigue ejecutándola y debe permanecer conectado y encendido. La dirección gratuita `trycloudflare.com` cambia al reiniciar el túnel; por eso el lanzador crea un QR nuevo en cada ejecución.

## Instalación y arranque

1. Instala las dependencias del proyecto desde PowerShell, en la carpeta del repositorio:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Instala Cloudflare Tunnel. El instalador no lo descarga ni ejecuta por ti:

   ```powershell
   winget install Cloudflare.cloudflared
   ```

   Cierra y vuelve a abrir la terminal después de instalar, si `cloudflared` todavía no aparece en `PATH`.

3. Inicia todo con doble clic en `iniciar_feria.bat` o desde PowerShell:

   ```powershell
   .\iniciar_feria.bat
   ```

   El lanzador inicia la web móvil en el puerto 8501, la pantalla de estadísticas en el 8502 y el túnel. Cuando aparece el enlace `https://...trycloudflare.com`, genera `qr_feria.png` y abre la pantalla de ranking en otra ventana del navegador. La consola debe permanecer abierta mientras dure el evento.

4. Si necesitas iniciar las páginas por separado para desarrollo local:

   ```powershell
   python -m streamlit run app_movil.py --server.port 8501
   ```

   En otra ventana:

   ```powershell
   python -m streamlit run ranking.py --server.port 8502
   ```

   La cámara del teléfono necesita el enlace HTTPS del túnel; una dirección local HTTP sirve solo para inspección local, no para probar la cámara de otro celular.

5. Para la **vista continua** de la cámara conectada directamente al portátil, inicia además el panel de video en otra terminal:

   ```powershell
   python -m streamlit run app_video.py
   ```

   La cámara y **Segmentación de instancias** se inician activadas al abrir esta vista; puedes apagarlas desde la barra lateral. La cámara es la del equipo que ejecuta Streamlit, no la cámara remota del celular. La autorización no puede saltarse: Windows puede requerir el acceso a la cámara para aplicaciones de escritorio en **Configuración > Privacidad y seguridad > Cámara**.

   En la página móvil, el navegador solicita su permiso al tocar el control de captura; después de tomar la foto se muestra la máscara segmentada y su etiqueta. Por seguridad, navegadores y sistemas operativos no permiten abrir una cámara sin autorización del usuario.

## Prueba antes del evento

1. Inicia el túnel y muestra el QR nuevo.
2. Prueba el QR desde un celular usando **datos móviles**, no el Wi-Fi de la casa ni la misma red del portátil. Comprueba que abre el enlace HTTPS y acepta el permiso de cámara que solicita el navegador.
3. Revisa la experiencia con **3 o 4 celulares distintos**, tanto Android como iPhone si están disponibles.
4. Repite la prueba con poca luz y confirma que se puede seleccionar una categoría manualmente cuando la IA no identifica el residuo.
5. Ensaya con el Wi-Fi del lugar del evento. Ten un respaldo: comparte datos móviles desde otro teléfono y vuelve a probar el enlace del túnel.
6. Confirma que una participación actualiza el ranking y las cifras en la pantalla grande. Recuerda que son confirmaciones de usuarios, no pesajes ni depósitos verificados.
7. Mantén el portátil conectado al cargador, con internet y sin suspensión automática. Coloca la pantalla de ranking en la ventana/monitor grande.

## Si falla el túnel o cambia el enlace

Si la consola indica que el túnel se cayó, o si reinicias el lanzador, el enlace anterior deja de ser el QR vigente. Detén el proceso con `Ctrl+C` y vuelve a ejecutar `iniciar_feria.bat`. Espera la nueva dirección y el nuevo archivo `qr_feria.png`; vuelve a imprimirlo o muéstralo en la pantalla grande. La ventana de ranking se actualiza automáticamente y recoge el archivo QR generado.

## Alternativa con ngrok

Si no puedes usar Cloudflare Tunnel, instala ngrok por separado y abre el túnel hacia el servicio móvil:

```powershell
ngrok http 8501
```

Usa la dirección HTTPS que ngrok muestre para generar el QR:

```powershell
python qr_generar.py https://TU-DOMINIO-NGROK
```

La alternativa manual no cambia la configuración del lanzador: deja las dos páginas Streamlit abiertas por separado y conserva el túnel durante el evento.

## Si la IA se equivoca

La clasificación depende de los pesos del modelo y de la calidad de la foto. Una sugerencia no es una garantía de material o reciclabilidad: sigue las reglas del gestor local. Si el modelo falla con objetos habituales del evento, conserva fotos de ejemplo solo con autorización y revisa el proceso de entrenamiento documentado en [TRAINING.md](./TRAINING.md). No se guardan las fotos de participación por defecto.
