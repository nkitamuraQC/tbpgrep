from .get_character import GetCharacter
from .schonflies import point_group_map
from .pglib import point_group, output_sym_op_name, find_operation_type
from .sym_op import apply_for_orb, get_diff
import numpy as np


class GetSALC:
    """
    Calculate symmetry-adapted linear combinations (SALCs).

    Takes point-group information, coordinates, and symmetry operations from
    a GetCharacter instance, then calculates site SALCs and their weights.
    """

    def __init__(self, getc: GetCharacter):
        """
        Parameters
        ----------
        getc : GetCharacter
            Instance used to calculate characters.
        """
        self.getc = getc
        self.pg = point_group_map[getc.pg]
        self.ir_ch = point_group[self.pg]  # Point group.
        self.pos = getc.pos
        self.translate = getc.trans
        self.rot = getc.rot
        self.rot_o3 = getc.rot_o3
        self.order = 4

    def _gen_site_amps(self):
        """
        Create an amplitude dictionary with a single unit component for each site.
        Returns
        -------
        results : list of dict
            List of amplitude dictionaries, one for each site.
        """
        results = []
        for coord in self.pos:
            amp_site = {}
            x, y, z = coord
            amp_site[(x, y, z)] = 1
            results.append(amp_site)
        return results

    def _search_op(self, op):
        """
        Find the point-group operation name that best matches the given O(3) matrix.
        Returns
        -------
        op_name : str or None
            Matching operation name, or None if no match is found.
        """
        op_name, disc = find_operation_type(op)
        op_name = output_sym_op_name(self.pg, op_name)
        return op_name


    def make_salc_site(self, sym_idx=0):
        """
        Calculate SALC weights for the specified symmetry-operation index.
        Currently supports only s-orbital-like symmetry.
        Args
        -------
        sym_idx : int
            Irreducible representation index.
        Returns
        -------
        weights : dict
            SALC weights for each site coordinate.
        """
        # Currently handles only s-orbital-like symmetry.
        # More precise handling requires orbital grid information.
        rot = self.rot
        rot_o3 = self.rot_o3
        trs = self.translate
        nops = self.rot.shape[0]
        site_amps = self._gen_site_amps()
        weights = {}
        for samp in site_amps:
            for xyz in samp:
                x, y, z = xyz
                x = round(x, self.order)
                y = round(y, self.order)
                z = round(z, self.order)
                weights[(x, y, z)] = 0
        for samp in site_amps:
            for n in range(nops):
                op_name = self._search_op(rot_o3[n])
                applied = apply_for_orb(samp, rot[n], trs[n])
                for xyz, amp in applied.items():
                    x, y, z = xyz
                    pos = np.array([x, y, z])
                    pos_diffs = get_diff(pos.copy(), None)
                    weights = self._get_new_weight(samp, amp, pos_diffs, weights, op_name, sym_idx)
                
        return weights
    
    def _get_new_weight(self, site_amp, amp, pos_diffs, weights, op_name, sym_idx):
        ok = False
        for xyz_ori in site_amp:
            x_, y_, z_ = xyz_ori
            pos_ori = np.array([x_, y_, z_])
            for pos_diff in pos_diffs:
                if np.linalg.norm(pos_ori - pos_diff) < 1e-6:
                    x_tr, y_tr, z_tr = pos_diff
                    x_tr = round(x_tr, self.order)
                    y_tr = round(y_tr, self.order)
                    z_tr = round(z_tr, self.order)
                    weights[(x_tr, y_tr, z_tr)] += amp * self.ir_ch[op_name][sym_idx]
                    ok = True
                    break
            if ok:
                break
        return weights
         

    def reconst_umat(self):
        """
        Reconstruct the wavefunction (Umat) from SALCs (not implemented).
        """
        raise NotImplementedError

    def get_ham(self):
        """
        Return the Hamiltonian in the SALC basis (not implemented).
        """
        raise NotImplementedError
