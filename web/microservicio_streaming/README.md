./mediamtx 

 ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp rtsp://localhost:8554/test

 en el navegador: http://localhost:8889/raspi2/

 Utilizamos WebRTC que tiene una latencia mucho menor que HLS con un delay de varios segundos

 MediaMTX puede grabar automaticamente los streams, sin necesidad de usar mqtt (puede tener otras funciones)


ffmpeg -re -f lavfi -i testsrc2=size=640x360:rate=30 -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp rtsp://localhost:8554/raspi2

ffmpeg -re -f lavfi -i testsrc=size=640x360:rate=30 -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp rtsp://localhost:8554/raspi1


