/* The exhibit this card names, or the whole collection: a classic script. */
(() => {
    const root = document.getElementById('root');
    // Every word goes in as text, whoever wrote it.
    const element = (tag, textContent) => Object.assign(document.createElement(tag), { textContent });
    const button = (text, onclick) => Object.assign(element('button', text), { type: 'button', onclick, style: 'margin: 0 8px 8px 0' });

    // The server's answer names the object, or says why there is none to show. One that a later press overtook
    // draws nothing.
    let turn = 0;
    async function show(path, draw) {
        const mine = ++turn;
        let parts;
        try {
            const answer = await (await OuroborosWidget.fetch(`/api/extensions/card_object/${path}`)).json();
            parts = answer.error ? [element('p', answer.error)] : draw(answer);
            if (answer.changed !== undefined) parts.push(button('Show it as it is now', () => showOne({ exhibit: answer.changed })));
        } catch (error) {
            parts = [element('p', `The museum did not answer: ${error.message}`), button('Try again', () => show(path, draw))];
        }
        if (path !== 'exhibits') parts.push(button('All exhibits', showAll));
        if (mine === turn) root.replaceChildren(...parts);
    }

    const showAll = () => show('exhibits', ({ exhibits }) => [
        element('h2', 'All exhibits'),
        ...exhibits.map(({ exhibit, name }) => button(name, () => showOne({ exhibit }))),
    ]);
    const showOne = (wanted) => show(`exhibit?${new URLSearchParams(wanted)}`, ({ name, version, text }) => [
        element('h2', `${name}, version ${version}`),
        element('p', text),
    ]);

    // The model wrote these numbers. They are checked as they came: in an address the list [7] reads as "7".
    function render(input) {
        if (input?.exhibit === undefined) return showAll();
        const { exhibit, version } = input;
        const wanted = version === undefined ? { exhibit } : { exhibit, version };
        if (Object.values(wanted).every(Number.isSafeInteger)) return showOne(wanted);
        root.replaceChildren(element('p', "Nothing to open: the exhibit's number or version is not a whole number."),
            button('All exhibits', showAll));
    }

    document.body.style.cssText = 'margin: 0; padding: 12px; font: 15px/1.4 system-ui, sans-serif';
    OuroborosWidget.onTheme((theme) => { document.documentElement.style.colorScheme = theme; });
    Promise.resolve(window.OuroborosWidget?.input).then((input) => render(input ?? null));
})();
