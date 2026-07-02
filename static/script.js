const video=document.getElementById("video");

const canvas=document.getElementById("canvas");

const button=document.getElementById("capture");

const loading=document.getElementById("loading");

const label=document.getElementById("label");

const score=document.getElementById("score");

navigator.mediaDevices.getUserMedia({

video:true

})

.then(stream=>{

video.srcObject=stream;

});

button.onclick=()=>{

loading.style.display="block";

const ctx=canvas.getContext("2d");

canvas.width=video.videoWidth;

canvas.height=video.videoHeight;

ctx.drawImage(video,0,0);

canvas.toBlob(blob=>{

const data=new FormData();

data.append("image",blob,"capture.jpg");

fetch("/predict",{

method:"POST",

body:data

})

.then(r=>r.json())

.then(res=>{

loading.style.display="none";

label.innerHTML=res.label;

score.innerHTML="Confidence : "+res.score.toFixed(2)+"%";

if(res.label==="REAL PHOTO"){

label.className="green";

}

else{

label.className="red";

}

});

},"image/jpeg");

}