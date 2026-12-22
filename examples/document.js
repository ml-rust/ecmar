const status = document.querySelector("#status");
Promise.resolve("Ready").then(message => {
    status.textContent = message;
});
