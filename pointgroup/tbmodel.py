from .pythtb_respack import w90, tb_model
from seekpath import get_path
import numpy as np
import spglib

class TBModel:
    """
    Wrap tight-binding models (Wannier90/pythtb/respack formats) and manage
    lattice, orbital, band, and symmetry-related k-point path information.
    """

    def __init__(
        self,
        wannier_path: str = None,
        wannier_prefix: str = None,
        wannier_plot: str = None,
        nk: list = [4, 1, 1],
        site_species: list = [0],
        site_nlm: list = [(1, 0, 0)],
        pythtb_obj: tb_model = None,
        lat: list = None, # [[1, 0, 0],[0, 1, 0],[0, 0, 1]],
        orb: list = None, # [[0, 0, 0]]
    ):
        """
        Parameters
        ----------
        wannier_path : str, optional
            Path to the Wannier90 output directory.
        wannier_prefix : str, optional
            Prefix of the Wannier90 files.
        wannier_plot : str, optional
            Name of the Wannier90 plot file.
        nk : list, optional
            Number of k-point divisions (default: [4, 1, 1]).
        site_species : list, optional
            List of site species.
        site_nlm : list, optional
            Orbital information for each site.
        pythtb_obj : tb_model, optional
            Existing pythtb object.
        """
        self.path = wannier_path
        self.prefix = wannier_prefix
        self.wannier_plot = wannier_plot
        self.nk = nk
        self.site_species = site_species
        self.site_nlm = site_nlm
        self.pythtb_obj = pythtb_obj
        self.cell = None
        self.pos = None
        self.Umat = None
        if pythtb_obj is not None:
            assert pythtb_obj._dim_r == 3

        self.path_sym = None
        self.path_coord = None
        self.kpts = None
        self.lat = lat
        self.orb = orb
        self.do_standard = False

    def init_tbmodel(self):
        assert self.lat is not None
        assert self.orb is not None
        if self.do_standard:
            cell = (self.lat, self.orb, self.site_species)
            ret = spglib.spglib.standardize_cell(cell)
            self.lat = ret[0]
            self.orb = ret[1]
        
        self.pythtb_obj = tb_model(3, 3, self.lat, self.orb)
        return
    
    def set_onsite(self, potentials: list):
        self.pythtb_obj.set_onsite(potentials)
        return
    
    def set_hop(self, t: float, siteidx1: int, siteidx2: int, ind_R: list):
        self.pythtb_obj.set_hop(t, siteidx1, siteidx2, ind_R)
        return



    def gen_pythtb(self, k=None):
        """
        Create the pythtb object and initialize lattice, orbital, k-point, and band data.
        Returns
        -------
        eval : ndarray
            Array of band energies.
        """
        if self.pythtb_obj is None:
            self.pythtb_obj = w90(self.path, self.prefix).model()
        self.cell = self.pythtb_obj._lat
        self.pos = self.pythtb_obj._orb
        # self.pos_with_corner = self._fill_corners()
        self._get_uniform_kpts()
        eval = self._get_bands(k=k)
        return eval

    def _fill_corners(self):
        """
        If the origin [0, 0, 0] is present, add corner coordinates translated by
        lattice vectors to self.pos.
        """
        pos_arr = np.zeros((3))
        flag = False
        for pos in self.pos:
            if pos == [0, 0, 0]:
                flag = True
        if flag:
            self.pos.append((pos_arr + self.cell[0]).tolist())
            self.pos.append((pos_arr + self.cell[1]).tolist())
            self.pos.append((pos_arr + self.cell[2]).tolist())
            self.pos.append((pos_arr + self.cell[0] + self.cell[1]).tolist())
            self.pos.append(
                (pos_arr + self.cell[0] + self.cell[1] + self.cell[2]).tolist()
            )

        return

    def get_sym_kpts(self):
        """
        Use seekpath to calculate the symmetry k-point path and coordinates,
        and store them in self.path, self.path_coord, and related attributes.
        """
        cell = self.cell
        pos = self.pos
        n = [i for i in range(len(pos))]
        struct = (cell, pos, n)
        res = get_path(struct)
        self.coord = res["point_coords"]
        self.path = res["path"]

        path_sym = []
        for i, p in enumerate(self.path):
            path_sym.append(p[0])
            if i == len(self.path) - 1:
                path_sym.append(p[1])

        path_coord = []
        for p in path_sym:
            path_coord.append(self.coord[p])

        self.path_coord = path_coord
        self.path_sym = path_sym
        return

    def _get_uniform_kpts(self):
        """
        Get the uniform k-point mesh from pythtb and store it in self.kpts.
        """
        self.kpts = self.pythtb_obj.k_uniform_mesh(self.nk)
        return

    def _get_bands(self, k=None):
        """
        Calculate bands at all k-points and store the eigenvectors (wavefunctions)
        in self.Umat.
        Returns
        -------
        eval : ndarray
            Array of band energies.
        """
        if k is not None:
            self.kpts = [k]
        (eval, evec) = self.pythtb_obj.solve_all(self.kpts, eig_vectors=True)
        self.Umat = evec
        return eval
