# Portfolio context

Keep this file current when Louis makes new decisions about the site.

## Purpose

This is Louis Sloot’s personal site. The redesign should reflect his experience doing AI safety work and his interest in continuing in the field. AI safety researchers and potential collaborators are the primary audience for the homepage. Dance has its own page and is part of the site’s personal identity.

## Chosen design

- Louis chose the third prototype, Foldout. Keep its print-poster feel, oversized red display type, paper background, and curved experience line. The two earlier concepts were set aside.
- Keep the copy plain and spare. Louis specifically disliked promotional taglines, extra cards, and a featured paper on the homepage.
- Keep all three pages mobile-friendly. The experience line runs left to right on desktop and top to bottom on phones.
- Site navigation and section links stay in the current tab. External web links and paper PDFs open in new tabs. Email links use the visitor’s mail handler.
- Link previews for all three pages use the red wordmark on the paper background in `visuals/link-preview.png`.

## Homepage

- Louis owns the bio copy in `index.html`. Place the short bio beneath the name on the left, and give the portrait its own half on desktop. Caption the portrait “Me and my people!”
- On desktop, balance the visible space between the header rule and the name with the space between the bio and the Experience rule.
- Timeline order is first year at CMU → bio/ML research in Wei Wu’s lab → second year at CMU → MLE @ Gray Swan → third year at CMU, in progress. The lab entry links to its research entry. “MLE @ Gray Swan” links to `https://grayswan.ai`.
- The homepage uses full-color rectangular portraits from the “Website Non-dance” Photos album. Keep each photo’s original proportions and give it a tilted Polaroid frame. “Another one” animates the exchange of prints and respects reduced motion. Start with a random photo and cycle through the collection before repeating. Show the control when there are at least two photos.
- Save the idea of clicking the portrait to flip it over and reveal a short note. Louis asked to defer this interaction.

## Research

- Keep the reverse-chronological index grouped by year so new work can be added easily.
- Each paper entry has an image of its actual first page. Both the image and the paper text link open the full PDF. Entries with a figure or poster can use those where appropriate.
- The December 2026 papers are the local PDFs `10_417_Final_Project_Final_Report.pdf` and `11_711_Final_Project_Proposal.pdf`. Both are labeled “Course project” and are unpublished elsewhere. ZeroDayBench links to its arXiv PDF. First-page images are in `visuals/papers/`.

## Dance

- Keep the page in light mode. Put the collage from the “Website Dance” Photos album at the top, followed by the performance section. Keep the collage short enough to fit on the opening screen when practical.
- Put the collage directly below the Dance heading. Louis asked to defer the Dance bio.
- The collage should feel campy and cute, like Polaroids scattered on a table. Use loose placement, overlap, and varied angles. Show about 20–30 photos from the album at a time.
- Give the outer prints breathing room to limit clipping. Keep the collage borderless.
- Add a “Shuffle photos” button. Gather the current prints into the center, swap the selection, then scatter the new prints. Respect reduced-motion preferences.
- On devices with a mouse or trackpad, hovering a print lifts it above the pile, straightens it, and enlarges it by 25% in place. Moving away restores its original size, angle, and layer.
- Show “Clips coming soon” with a curved red arrow and a handwritten “That’s me!” note pointing to the video card. Louis wants to hold back the supplied “42 Nagasaki” clip for now.
- Publish the web-sized album photos. Keep the original exports and the deferred clip local.

## Repository

- GitHub Pages serves the three HTML pages, shared CSS, and timeline JavaScript directly. The README covers local preview, paper thumbnails, and adding clips.
- The Projects and Blog pages were removed. The former blog posts are preserved as source in `drafts/blog/` alongside the older drafts in `drafts/`.
