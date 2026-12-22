// Each call to counter() creates a new binding captured by the returned function.
function counter() {
    let value = 0;
    return () => ++value;
}

const next = counter();
const independent = counter();
console.log(next(), next(), independent());
next();
