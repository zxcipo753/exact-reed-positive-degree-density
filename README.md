# Exact Reed colorings at every positive degree density for small cliques

Qian Peng (corresponding author, qianpeng@student.unimelb.edu.au) and Peiwei Wu. December 9, 2026. Version 1.0.0. [Qian Peng’s ORCID](https://orcid.org/0009-0009-2486-2485) · [Peiwei Wu’s ORCID](https://orcid.org/0009-0008-3096-1669)

For a graph on $n$ vertices, put $p=\Delta+1$, $w=\omega(G)$ and $K=\lceil(p+w)/2\rceil$. For every fixed $c>0$, sufficiently large graphs with $\Delta\ge cn$ and $w\le\beta(c)n$ admit a proper $K$-coloring. More precisely, for fixed integer $r\ge3$ and $0<\xi<1-2/r$, every color class can have size at most $r$ if $p\ge(2/r+\xi)n$ and $w\le\beta(r,\xi)n$. The proof identifies the induced parts that need almost the whole palette and repairs complementary matchings so those parts can share labels. [Manuscript](exact_reed_positive_density.pdf) · [LaTeX source with both figures](exact_reed_positive_density.tex)

## Consequences and boundaries

- In a sufficiently large host of order $N=rK$ with at least $\lambda N$ universal vertices and sufficiently small independence ratio, minimum degree $N-2K+\alpha(F)$ guarantees a $K_r$-factor. For every $0<\lambda<1-2/r$, examples one degree lower have no factor.
- At every order, the Reed bound holds if each neighborhood contains at most $p^2/300$ nonadjacent pairs. Blocks of order at most $21p/20$ also suffice when each vertex has at most $K/9$ exterior neighbors.
- Nine explicit open bands extend below $p/n+w/n=1$. Their widths vanish at the junctions. At smaller clique sizes, $\Delta\ge cn$ and $w\le n^{1/2-\eta}$ give $\chi\le(1/3+o(1))p$. The coefficient is sharp for clique exponents strictly between $1/3$ and $1/2$.
- The size-$r$ capacity can fail below $p/n=2/r$. The assertion with the same cap at exact equality remains open in this work.

The earlier paper of Q. Peng and P. Wu proves the bound for arbitrary clique number under $\Delta\ge2n/3+100n^{5/6}$. [Reed’s bound above two thirds of the order, December 9, 2026](https://doi.org/10.5281/zenodo.24991036)

## Reproduction

Use Tectonic and Python 3.8 or later in this directory.

~~~sh
tectonic exact_reed_positive_density.tex
OMP_NUM_THREADS=1 python3 -B verify_exact_reed.py
~~~

The program runs single-threaded with the Python standard library and fixed seeds. It writes a deterministic JSON summary. Pass `--output PATH` to use another destination. The checks include 3,645 three-cell linear programs, 80 larger programs with exact certificates, 526,919 matching-layer pairs, a 116-vertex coloring after two changes of partners, and an exact independence-number computation on the odd core giving the factor obstruction. The general results are proved in the manuscript. [Verifier](verify_exact_reed.py) · [Computed summary](verification_summary.json)

The manuscript, figures, documentation, and verification summary use CC BY 4.0. The Python verifier uses the MIT License. [License terms](LICENSE) · [Citation metadata](CITATION.cff)
