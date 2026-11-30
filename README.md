# A Multi-Area Coordinated Learning Framework for Scalable AC-OPF in Large Transmission Networks

An interactive, static research microsite by R. M. Yousefi and A. S. Dobakhshari, Faculty of Engineering, University of Guilan, Rasht, Iran.

## GitHub Pages

The site uses relative page and asset links, with optional Google Fonts and system-font fallbacks. Extract the supplied flat ZIP directly into a repository root so `index.html`, `code.html`, `styles.css`, `app.js`, `assets/`, and `code.py` are at the root. Then open **Settings → Pages**, choose **Deploy from a branch**, select `main` and `/(root)`, and save. Pages serves the Python source for inspection and download; it does not run Python or the simulation.

## Research scope

The supplied article abstract describes area decomposition, inter-area coupling, local bus-level refinement, and experiments on large interconnected networks. The attached script is explicitly synthetic-only: no OPF solver generates its labels. It creates analytical synthetic dispatch and state targets, defaults to case14 with 2,000 samples and two areas, and leaves post-projection AC power-flow checks disabled. This script alone does not reproduce or verify the abstract's stated large-network experimental findings. No numeric results are invented or included in this microsite.

The network and model explorers are explanatory visuals; they do not run clustering, power flow, training, or OPF in the browser.
