# Portfolio context

Keep this file current when Louis makes new decisions about the site.

## Purpose

This is Louis Sloot’s personal site. The redesign should reflect his experience doing AI safety work and his interest in continuing in the field. AI safety researchers and potential collaborators are the primary audience for the homepage. Dance has its own page and is part of the site’s personal identity.

## Chosen design

- Louis chose the third prototype, Foldout. Keep its print-poster feel, oversized red display type, paper background, and curved experience line. The two earlier concepts were set aside.
- Keep the copy plain and spare. Louis specifically disliked promotional taglines, extra cards, and a featured paper on the homepage.
- Keep all three pages mobile-friendly. The experience line runs left to right on desktop and top to bottom on phones.
- Site navigation and section links stay in the current tab. External web links and paper PDFs open in new tabs. Email links use the visitor’s mail handler.

## Homepage

- Louis will write the bio. The current two sentences in `index.html` are placeholder copy.
- Timeline order is first year at CMU → bio/ML research in Wei Wu’s lab → second year at CMU → MLE @ Gray Swan → third year at CMU, in progress. The lab entry links to its research entry. “MLE @ Gray Swan” links to `https://grayswan.ai`.
- The homepage uses a full-color rectangular portrait with a simple “Another one” shuffle. Use a random first photo and cycle through the collection before repeating. The original color portrait is the fallback until Louis adds more photos. Show the control when there are at least two.
- Save the idea of clicking the portrait to flip it over and reveal a short note. Louis asked to defer this interaction.

## Research

- Keep the reverse-chronological index grouped by year so new work can be added easily.
- Each paper entry has an image of its actual first page. Both the image and the paper text link open the full PDF. Entries with a figure or poster can use those where appropriate.
- The December 2026 papers are the local PDFs `10_417_Final_Project_Final_Report.pdf` and `11_711_Final_Project_Proposal.pdf`. Both are labeled “Course project” and are unpublished elsewhere. ZeroDayBench links to its arXiv PDF. First-page images are in `visuals/papers/`.

## Dance

- Keep the page in light mode. The current layout has space for one featured performance clip and two smaller clips. Louis wants to add a few clips he can share.
- Once Louis supplies the photos, the main visual should be a large, campy, cute collage of dance photos and photos with dance friends. Think Polaroids scattered on a table, with loose placement and overlap. Louis is considering either a backdrop or a large composition near the top. The placement is still open.
- The photos are pending. Wait for his uploads before building the collage.

## Repository

- GitHub Pages serves the three HTML pages, shared CSS, and timeline JavaScript directly. The README covers local preview, paper thumbnails, and adding clips.
- The Projects and Blog pages were removed. The former blog posts are preserved as source in `drafts/blog/` alongside the older drafts in `drafts/`.
