from .tbmodel import TBModel
import spglib
from .sym_op import (
    apply_sym_for_all,
    apply_sym_single,
    apply_for_orb,
    check_symmetry,
    check_symmetry2
)
import numpy as np
from .pglib import tr2o3
from .schonflies import point_group_map
from .utils import logger
from .pglib import find_operation_type

class GetCharacter:
    """
    Utilities for calculating point- and space-group characters
    (representation traces) from a tight-binding model.

    Provides helpers to retrieve symmetry operations with spglib, obtain
    orbital and site amplitudes, and calculate characters.
    """

    def __init__(self, tbmodel: TBModel):
        """
        Parameters
        ----------
        tbmodel : TBModel
            Tight-binding model instance.
        """
        self.tbmodel = tbmodel
        self.spg = None
        self.pg = None
        self.symm_ops = None
        self.rot = None
        self.rot_o3 = None
        self.trans = None
        self.Umat = tbmodel.Umat  # site, k, band
        self.dataset = None
        self.nsymm_ops = 0
        self.pos = self.tbmodel.pos  # nsite, ndim
        self.tbcell = self.tbmodel.cell
        self.site_species = self.tbmodel.site_species
        self.site_nlm = self.tbmodel.site_nlm
        self.use_trace = True

    def _gen_space_group(self):
        """
        Get the space group (international symbol) with spglib and store it in self.spg.
        """
        cell = (self.tbmodel.cell, self.tbmodel.pos, self.tbmodel.site_species)
        if self.dataset is None:
            self.dataset = spglib.spglib.get_symmetry_dataset(cell)
        self.spg = self.dataset["international"]
        return

    def _gen_point_group(self):
        """
        Get the point group (point-group symbol) with spglib and store it in self.pg.
        """
        cell = (self.tbmodel.cell, self.tbmodel.pos, self.tbmodel.site_species)
        if self.dataset is None:
            self.dataset = spglib.spglib.get_symmetry_dataset(cell)
        self.pg = self.dataset["pointgroup"]
        return

    def _get_symm_ops(self):
        """
        Get all symmetry operations (rotations and translations) with spglib,
        convert the rotations to O(3) matrices, and store them in self.rot_o3.
        """
        cell = (self.tbmodel.cell, self.tbmodel.pos, np.array(self.site_species))
        self.symm_ops = spglib.spglib.get_symmetry(cell)
        self.rot = self.symm_ops["rotations"]
        self.trans = self.symm_ops["translations"]

        self.rot_o3 = np.zeros_like(self.rot)
        for i in range(self.rot_o3.shape[0]):
            R = self.rot[i, :, :]
            self.rot_o3[i, :, :] = tr2o3(self.tbcell, R)
        return self.rot.shape[0]

    def _get_site_amps(self, kidx, orb_idx):
        """
        Get the site amplitudes (wavefunction components) for the specified
        k-point and band. For a site at the origin, also register its
        lattice-vector translations.

        Parameters
        ----------
        kidx : int
            K-point index.
        orb_idx : int
            Band (orbital) index.

        Returns
        -------
        site_amps : dict
            Dictionary mapping (x, y, z) coordinates to amplitudes.
        """
        site_amps = {}
        umat = self.Umat[:, kidx, orb_idx]  # nsite
        pos = self.tbmodel.pos  # nsite, (x, y, z)
        nsites = pos.shape[0]
        for i in range(nsites):
            x, y, z = pos[i]
            site_amps[(x, y, z)] = umat[i]
            # current_pos = np.array([x, y, z])
            # if np.linalg.norm(current_pos) < 1e-6:
            #     x, y, z = current_pos+self.tbcell[0]
            #     site_amps[(x, y, z)] = umat[i]
            #     x, y, z = current_pos+self.tbcell[1]
            #     site_amps[(x, y, z)] = umat[i]
            #     x, y, z = current_pos+self.tbcell[2]
            #     site_amps[(x, y, z)] = umat[i]
            #     x, y, z = current_pos+self.tbcell[0]+self.tbcell[1]
            #     site_amps[(x, y, z)] = umat[i]
            #     # Sum of three lattice vectors.
            #     x, y, z = current_pos + self.tbcell[0] + self.tbcell[1]
            #     site_amps[(x, y, z)] = umat[i]
            #     x, y, z = current_pos + self.tbcell[0] + self.tbcell[2]
            #     site_amps[(x, y, z)] = umat[i]
            #     x, y, z = current_pos + self.tbcell[1] + self.tbcell[2]
            #     site_amps[(x, y, z)] = umat[i]
            #     # Sum of three lattice vectors, split across lines for readability.
            #     vec = self.tbcell[0] + self.tbcell[1] + self.tbcell[2]
            #     x, y, z = current_pos + vec
            #     site_amps[(x, y, z)] = umat[i]
        return site_amps

    def _get_grid_amps(self, kidx, orb_idx):
        """
        Get grid amplitudes (wavefunction components) (not implemented).
        """
        raise NotImplementedError

    def get_ch_occnum_vector(self):
        """
        Return the character occupation-number vector (not implemented).
        """
        raise NotImplementedError

    def get_character(self, kidx=0, orb_idx=0, op_idx=0, mode="site"):
        """
        Calculate the character for the specified k-point, band, and symmetry operation.

        Parameters
        ----------
        kidx : int
            K-point index.
        orb_idx : int
            Band (orbital) index.
        symm_idx : int
            Symmetry-operation index.
        mode : str
            'site' or 'grid' (default: 'site').

        Returns
        -------
        character : float or complex
            Character value.
        """
        self._gen_point_group()
        self._gen_space_group()
        self._get_symm_ops()
        if mode == "site":
            amps = self._get_site_amps(kidx, orb_idx)
        elif mode == "grid":
            amps = self._get_grid_amps(kidx, orb_idx)
        else:
            raise NotImplementedError

        rot = self.rot[op_idx]
        trs = self.trans[op_idx]
        try:
            logger.info(f"pg: {point_group_map[self.pg]}")
        except KeyError:
            raise KeyError("Point group is not Found.")
        logger.info(f"rot: {rot}")
        logger.info(f"trs: {trs}")
        if mode == "site":
            result = apply_for_orb(amps, rot, trs)
            logger.info(f"before: {amps}")
            logger.info(f"after: {result}")
            if self.use_trace:
                op_name, _ = find_operation_type(self.rot_o3[op_idx])
                charcter = check_symmetry2(amps, result)
                logger.info(f"op_name: {op_name}, character: {charcter}")
            else:
                charcter = check_symmetry(amps, result)
                logger.info(f"character: {charcter}")
            return charcter

        elif mode == "grid":
            raise NotImplementedError
        else:
            raise NotImplementedError
