"""
Combined data augmentation module
Includes seven augmentation methods that can be enabled independently or combined.
"""

import torch
import numpy as np
import random
from scipy.signal import hilbert
from braindecode.augmentation import FTSurrogate


class CombinedAugment():
    def __init__(self,
                 # Channel reflection
                 cr_aug=False,
                 left_channels=None,
                 right_channels=None,
                 
                 # Frequency shift
                 freq_shift_aug=False,
                 freq_mode=0.2,
                 freq_shift_settings='both',
                 sample_rate=250,
                 
                 # Frequency surrogate (FTSurrogate)
                 freq_surr_aug=False,
                 phase_noise_magnitude=0.5,
                 channel_indep=False,
                 
                 # Half-sample augmentation
                 hs_aug=False,
                 middle_channels=None,
                 seed=42,
                 
                 # Scaling augmentation
                 mult_aug=False,
                 mult_mode=0.05,
                 mult_settings='both',
                 
                 # Amplitude inversion
                 neg_aug=False,
                 
                 # Noise augmentation
                 noise_aug=False,
                 noise_mode=2):

        # Channel reflection
        self.cr_aug = cr_aug
        self.left_channels = left_channels if left_channels is not None else []
        self.right_channels = right_channels if right_channels is not None else []
        
        # Frequency shift
        self.freq_shift_aug = freq_shift_aug
        self.freq_mode = freq_mode
        self.freq_shift_settings = freq_shift_settings
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate
        
        # Frequency surrogate
        self.freq_surr_aug = freq_surr_aug
        self.phase_noise_magnitude = phase_noise_magnitude
        self.channel_indep = channel_indep
        if freq_surr_aug:
            self.ft_surrogate = FTSurrogate(probability=1.)
        
        # Half-sample augmentation
        self.hs_aug = hs_aug
        self.middle_channels = middle_channels if middle_channels is not None else []
        self.seed = seed
        
        # Scaling
        self.mult_aug = mult_aug
        self.mult_mode = mult_mode
        self.mult_settings = mult_settings
        
        # Amplitude inversion
        self.neg_aug = neg_aug
        
        # Noise
        self.noise_aug = noise_aug
        self.noise_mode = noise_mode
        
        # Validate channel configuration
        if (cr_aug or hs_aug) and len(self.left_channels) != len(self.right_channels):
            raise ValueError(f"The numbers of left and right channels must match! Left: {len(self.left_channels)}, Right: {len(self.right_channels)}")


    def __call__(self, x, y):
        """
        Apply data augmentation
        
        Args:
            x: torch.Tensor, [B, 1, H, T] Input EEG data
            y: torch.Tensor, [B] Labels
            
        Returns:
            aug_x: torch.Tensor, augmented data
            aug_y: torch.Tensor, labels
        """
        out_x = [x]
        out_y = [y]
        
        # 1. Channel reflection
        if self.cr_aug and len(self.left_channels) > 0:
            aug_x = self._channel_reflection(x)
            out_x.append(aug_x)
            out_y.append(y)
        
        # 2. Frequency shift
        if self.freq_shift_aug:
            aug_x = self._freq_shift(x)
            if self.freq_shift_settings == 'both':
                out_x.append(aug_x)
                out_y.append(y.repeat(2))
            else:
                out_x.append(aug_x)
                out_y.append(y)
        
        # 3. Frequency surrogate
        if self.freq_surr_aug:
            aug_x = self._freq_surr(x)
            out_x.append(aug_x)
            out_y.append(y)
        
        # 4. Half-sample augmentation
        if self.hs_aug and len(self.left_channels) > 0:
            aug_x, aug_y = self._half_sample(x, y)
            if aug_x is not None:
                out_x.append(aug_x)
                out_y.append(aug_y)
        
        # 5. Scaling
        if self.mult_aug:
            aug_x = self._mult(x)
            if self.mult_settings == 'both':
                out_x.append(aug_x)
                out_y.append(y.repeat(2))
            else:
                out_x.append(aug_x)
                out_y.append(y)
        
        # 6. Amplitude inversion
        if self.neg_aug:
            aug_x = self._negative(x)
            out_x.append(aug_x)
            out_y.append(y)
        
        # 7. Noise
        if self.noise_aug:
            aug_x = self._noise(x)
            out_x.append(aug_x)
            out_y.append(y)
        
        # Concatenate and shuffle
        x = torch.cat(out_x, 0)
        y = torch.cat(out_y, 0)
        idx = torch.randperm(x.shape[0])
        return x[idx], y[idx]


    def _channel_reflection(self, x):
        """Channel reflection - Swap left- and right-hemisphere channels"""
        x_transformed = x.clone()
        for i in range(len(self.left_channels)):
            left_ch = self.left_channels[i]
            right_ch = self.right_channels[i]
            x_transformed[:, :, left_ch, :] = x[:, :, right_ch, :]
            x_transformed[:, :, right_ch, :] = x[:, :, left_ch, :]
        return x_transformed


    def _freq_shift(self, x):
        """Frequency shift - using the Hilbert transform"""
        B, C, H, T = x.shape
        x_np = x.cpu().numpy()
        
        if self.freq_shift_settings == 'pos':
            x_shifted = self._freq_shift_batch(x_np, self.freq_mode, H, T)
            return torch.from_numpy(x_shifted).float().to(x.device)
        elif self.freq_shift_settings == 'neg':
            x_shifted = self._freq_shift_batch(x_np, -self.freq_mode, H, T)
            return torch.from_numpy(x_shifted).float().to(x.device)
        else:  # 'both'
            x_high = self._freq_shift_batch(x_np, self.freq_mode, H, T)
            x_low = self._freq_shift_batch(x_np, -self.freq_mode, H, T)
            x_both = np.concatenate([x_high, x_low], axis=0)
            return torch.from_numpy(x_both).float().to(x.device)


    def _freq_shift_batch(self, x, f_shift, num_channels, num_timesamples):
        """Apply frequency shifting to a batch."""
        B = x.shape[0]
        shifted_batch = np.zeros_like(x)
        
        for b in range(B):
            sample = x[b, 0, :, :]
            shifted_sample = self._freq_shift_single(sample, f_shift, num_channels)
            shifted_batch[b, 0, :, :] = shifted_sample
        
        return shifted_batch


    def _freq_shift_single(self, x, f_shift, num_channels):
        """Apply frequency shifting to one sample."""
        shifted_sig = np.zeros(x.shape)
        len_x = x.shape[1]
        
        padding_len = 2 ** self._nextpow2(len_x)
        padding = np.zeros((num_channels, padding_len - len_x))
        
        with_padding = np.hstack((x, padding))
        hilb_T = hilbert(with_padding, axis=1)
        
        t = np.arange(0, padding_len)
        shift_func = np.exp(2j * np.pi * f_shift * self.dt * t)
        
        for i in range(num_channels):
            shifted_sig[i, :] = (hilb_T[i, :] * shift_func)[:len_x].real
        
        return shifted_sig


    def _nextpow2(self, x):
        """Return the exponent of the smallest power of two greater than or equal to x."""
        return int(np.ceil(np.log2(np.abs(x))))


    def _freq_surr(self, x):
        """Frequency surrogate - using FTSurrogate"""
        B, C, H, T = x.shape
        x_input = x.squeeze(1)
        
        x_transformed, _ = self.ft_surrogate.operation(
            x_input.float(), 
            None, 
            self.phase_noise_magnitude, 
            self.channel_indep
        )
        
        return x_transformed.unsqueeze(1)


    def _half_sample(self, x, y):
        """Half-sample augmentation - Randomly combine hemispheres from samples of the same class"""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        
        B, C, H, T = x.shape
        x_np = x.cpu().numpy().squeeze(1)
        y_np = y.cpu().numpy()
        
        llist = [i for i in range(len(y_np)) if y_np[i] == 0]
        rlist = [i for i in range(len(y_np)) if y_np[i] == 1]
        
        if len(llist) < 2 or len(rlist) < 2:
            return None, None
        
        Xl = x_np[llist, :, :]
        Xr = x_np[rlist, :, :]
        
        Xl_left = Xl[:, self.left_channels, :]
        Xl_right = Xl[:, self.right_channels, :]
        Xl_middle = Xl[:, self.middle_channels, :]
        
        Xr_left = Xr[:, self.left_channels, :]
        Xr_right = Xr[:, self.right_channels, :]
        Xr_middle = Xr[:, self.middle_channels, :]
        
        llen = list(range(0, len(llist)))
        rlen = list(range(0, len(rlist)))
        
        transformedL2L = np.zeros((len(llist), H, T))
        transformedR2R = np.zeros((len(rlist), H, T))
        
        clist = self.left_channels + self.middle_channels + self.right_channels
        real_list = [clist.index(h) for h in range(0, H)]
        
        for i in range(len(llist)):
            kl = random.choice([ele for ele in llen if ele != i])
            L2L = np.concatenate((Xl_left[kl, :, :], Xl_middle[i, :, :], Xl_right[i, :, :]), axis=0)
            L2L = np.take(L2L, real_list, axis=0)
            transformedL2L[i, :, :] = L2L
        
        for i in range(len(rlist)):
            kr = random.choice([ele for ele in rlen if ele != i])
            R2R = np.concatenate((Xr_left[i, :, :], Xr_middle[i, :, :], Xr_right[kr, :, :]), axis=0)
            R2R = np.take(R2R, real_list, axis=0)
            transformedR2R[i, :, :] = R2R
        
        aug_data = np.concatenate((transformedL2L, transformedR2R), axis=0)
        aug_labels = np.concatenate((np.zeros(len(llist)), np.ones(len(rlist))), axis=0)
        
        aug_x = torch.from_numpy(aug_data).float().unsqueeze(1).to(x.device)
        aug_y = torch.from_numpy(aug_labels).long().to(y.device)
        
        return aug_x, aug_y


    def _mult(self, x):
        """Scaling - Increase or decrease signal amplitude."""
        if self.mult_settings == 'pos':
            return x * (1 - self.mult_mode)
        elif self.mult_settings == 'neg':
            return x * (1 + self.mult_mode)
        else:  # 'both'
            x1 = x * (1 + self.mult_mode)
            x2 = x * (1 - self.mult_mode)
            return torch.cat([x1, x2], 0)


    def _negative(self, x):
        """Amplitude inversion - Invert signal amplitude."""
        return -1 * x


    def _noise(self, x):
        """Noise - Add random noise scaled by the signal standard deviation."""
        std = x.std(dim=(1, 2, 3), keepdim=True)
        rand = torch.rand_like(x) - 0.5
        x_new = x + rand * std / self.noise_mode
        return x_new


    def get_enabled_augmentations(self):
        """Return the names of enabled augmentation methods."""
        enabled = []
        if self.cr_aug:
            enabled.append('CR(Channel reflection)')
        if self.freq_shift_aug:
            enabled.append(f'FreqShift(Frequency shift_{self.freq_mode}Hz_{self.freq_shift_settings})')
        if self.freq_surr_aug:
            enabled.append(f'FreqSurr(Frequency surrogate_pnm{self.phase_noise_magnitude})')
        if self.hs_aug:
            enabled.append('HS(Half-sample augmentation)')
        if self.mult_aug:
            enabled.append(f'Mult(Scaling_{self.mult_mode}_{self.mult_settings})')
        if self.neg_aug:
            enabled.append('Neg(Amplitude inversion)')
        if self.noise_aug:
            enabled.append(f'Noise(Noise_factor{self.noise_mode})')
        
        if not enabled:
            enabled.append('Baseline(No Augmentation)')
        
        return enabled
