let images = [
"/static/img1.jpg",
"/static/img2.webp",
"/static/img3.webp"
]

let i = 0

setInterval(function(){

i++

if(i >= images.length){
i = 0
}

document.getElementById("slide").src = images[i]

},3000)