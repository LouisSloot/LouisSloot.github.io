# Louis Sloot

Personal site built with HTML and CSS. GitHub Pages serves it directly, with no build step.

## Edit the site

- [Homepage](index.html) contains the bio and experience timeline. [site.js](site.js) draws the line between the timeline stops. The labels and links are in the HTML.
- Add more portrait photos to the `more-portraits` template in [index.html](index.html) as `img` elements with descriptive alt text. The “Another one” button appears once there are two photos to shuffle.
- [Research](research.html) groups work by year. To add a paper, copy a paper entry into the appropriate year, update its details, and point both the text link and thumbnail at the full PDF. Keep first-page images in [visuals/papers](visuals/papers). When adding a year, use a unique heading ID and the same ID in the section’s `aria-labelledby`.
- [Dance](dance.html) lists collage photos in the `dance-photos` template. [dance.js](dance.js) draws a different scatter when the visitor shuffles. Add more videos as figures in the performances section.
- [Style](style.css) is shared across all three pages. Barlow Condensed is bundled as a fallback for DIN Condensed. See its [license](fonts/OFL.txt).
- The former blog posts are preserved as HTML source in [drafts/blog](drafts/blog).

To render the first page of a local paper with Poppler and ImageMagick:

```sh
pdftoppm -hide-annotations -f 1 -l 1 -scale-to 960 -singlefile -png my-paper.pdf /tmp/paper-first-page
magick /tmp/paper-first-page.png -strip -quality 86 visuals/papers/my-paper.webp
```

## Preview locally

Run `python3 -m http.server` from the repository root, then visit <http://localhost:8000>.
